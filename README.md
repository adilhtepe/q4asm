# q4asm

**An inference engine and OpenAI-compatible server for one language model on one machine,
written entirely in x86-64 assembly.**

q4asm runs Qwen4-35B-A3B (a 35-billion-parameter mixture-of-experts model, GGUF
architecture `qwen4exp`) on a two-socket Xeon server from 2013. It is 13,000 lines of GNU
assembler, links to nothing, and builds into a static binary of 140 KB. On that server it
generates text 1.5 to 2 times as fast as llama.cpp does with the same model file, and
produces text of the same quality.

![From a chat request to the two processor sockets](docs/img/overview.svg)

## Why it exists

The owner of the server wanted an engine written for exactly this model and exactly this
hardware, in assembly from the first instruction to the last, fast above all, with an
endpoint that an agent framework can connect to, and without giving up quality
([D7](docs/decisions.md#d7)). A general engine has to serve every model on every
processor. This one may assume everything: the shapes of the matrices, the number of
cores, which half of which matrix lies on which socket, how wide a cache line pair is.

## Results

![Generation speed: q4asm and llama.cpp](docs/img/speed.svg)

| Request (generation, tokens per second) | llama.cpp server | q4asm |
|---|---|---|
| A 430-token file written again with one name changed | 23.3 | 57.1 |
| New code | 16.3 | 33.4 |
| Turkish prose | 15.4 | 29.1 |
| A task the server did before, in a new conversation | | 38.1 |
| Prompt processing | 32 to 46 | 53 to 77 |

Same machine, 24 threads, temperature 0, through the HTTP endpoint. The llama.cpp server
ran with its own speculative decoding. The two columns were not measured on the same day;
dates, conditions and every other measurement are in [docs/plan.md](docs/plan.md).

**Quality.** The products use the same integer arithmetic on the same quantized weights as
llama.cpp. On a 2600-token text the perplexity of q4asm lies inside or next to the range
of llama.cpp's own results with two batch sizes, and q4asm agrees with llama.cpp on the
most likely token about as often as llama.cpp agrees with itself (95.6% and 96.9% against
95.5% and 98.0%). Speculative decoding does not change a single token: it is checked
against plain decoding by the test suite.

**The ceiling.** One pass of the model reads 2.9 GB of weights, and the memory of this
server delivers 91.5 GB/s. That allows 31 passes a second and, with drafts, about 41
tokens per second of new text if the arithmetic cost nothing. The 40 tokens per second
the owner asked for are reached and passed where text repeats its context (edits, files
written again) or what the server generated before, not on text that is new in both
senses. [docs/performance.md](docs/performance.md) tells that
story with its measurements.

## How it works

### One program from the socket to the memory bus

There is no layer the project does not own. `http.s` reads the request, `json.s` parses
it, `chat.s` renders the chat template and handles tools and sampling, `gen.s` drives
speculative decoding, `model.s` is the forward pass, `qdot.s` and `blas.s` are the
kernels, `thread.s` is the thread pool, `fiber.s` runs two requests at a time. The program talks to Linux through system calls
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
pass. After every pass the draft head proposes the next token or two; the following pass
verifies them together with the real token, and every correct draft is a token that cost
no read of its own. When the model is repeating text that is already in its context, up
to 15 tokens are verified in one pass. The model's own choice decides at every position,
so the output is exactly that of plain decoding.

![Speculative decoding](docs/img/speculative.svg)

## Quick start

Requirements: Linux on x86-64 with AVX and F16C, GNU binutils (`as`, `ld`), `make`, and
the two split files of the model (`...-UD-Q4_K_XL-00001-of-00002.gguf` and
`...-00002-of-00002.gguf`). The thread placement assumes the processor numbering of the
target server; see [docs/hardware.md](docs/hardware.md#running-it-on-another-machine).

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
tools, the usual sampling parameters), `/v1/models` and `/health`. It keeps the state of
the last conversation, so a request that continues it pays only for the new tokens.
Commands, options, limits and the provider entry for an agent framework are in
[docs/usage.md](docs/usage.md); `deploy/q4asm.service` is a systemd unit.

## Branches

| Branch | What it is |
|---|---|
| [`main`](https://github.com/adilhtepe/q4asm/tree/main) | The engine with documentation that does not depend on where it runs. Paths, accounts and services of the development server are left out: the two paths the checks need go into `local.mk`, the systemd unit is a template. |
| [`dl360p`](https://github.com/adilhtepe/q4asm/tree/dl360p) | `main` plus the complete record of the one machine the engine was written and measured on (an HP ProLiant DL360p Gen8): its hardware as the system reports it, memory modules and cache geometry, kernel settings, tool versions, where the model and the reference build are, the services and the rules for working next to them, and a table of every constant in the source that was chosen by a measurement there. Start at [`docs/machine.md`](https://github.com/adilhtepe/q4asm/blob/dl360p/docs/machine.md). |
| [`laptop`](https://github.com/adilhtepe/q4asm/tree/laptop) | A port to one laptop (Intel Core Ultra 5 225H, 32 GB, Arc 130T): AVX2 and VNNI kernels, the expert weights left in the mapped file, and `gpu/q4g`, which runs prompt batches on the integrated GPU. Branched from `main` at `fa0f1f3`. |
| [`mbp2019`](https://github.com/adilhtepe/q4asm/tree/mbp2019) | This branch: `laptop` plus a build for one MacBook Pro (13-inch, 2019: Core i5-8279U, 8 GB, macOS 10.14.6). The same engine as a static Mach-O program whose system calls go through a macOS layer (`src/macos.s`), a Q8_0 kernel for AVX2 without VNNI, and read-ahead of the chosen experts, because the model is four times the memory. Built on Linux (`make q4asm-macos`). Start at [docs/machine.md](docs/machine.md). |

The source code is the same on `main` and `dl360p`. The engine itself stays specific to its
processor on `main` too: what that means, and what another machine would need, is in
[docs/hardware.md](docs/hardware.md).

## Repository layout

| Path | What is there |
|---|---|
| `src/` | The engine: 17 assembly files and their shared definitions (`defs.inc`) |
| `tests/` | The checks, in Python and C++: reference tool for llama.cpp, comparisons, server tests |
| `docs/` | Documentation (below) and its figures (`docs/img/`) |
| `SPEC.md` | The mathematics of the model's forward pass |
| `tools/` | `membw.c` measures what the memory of a machine delivers, `figures.py` draws the figures, `snap.sh` packs the sources before scripted edits |
| `deploy/` | The systemd unit |
| `Makefile` | `make` builds, `make check` runs the test suite |

## Documentation

| Read this | To learn |
|---|---|
| [docs/architecture.md](docs/architecture.md) | How a request becomes tokens: modules, data flow, threads, state, speculative decoding |
| [docs/model.md](docs/model.md) | What the model computes, block by block, in plain words |
| [docs/hardware.md](docs/hardware.md) | The target processor and what was taken into account for it |
| [docs/performance.md](docs/performance.md) | Where the time goes, what made it faster, what did not, and the limit |
| [docs/testing.md](docs/testing.md) | How correctness is established against llama.cpp |
| [docs/usage.md](docs/usage.md) | Commands, options, routes, limits |
| [SPEC.md](SPEC.md) | The exact forward pass, section by section |
| [docs/decisions.md](docs/decisions.md) | Every decision with its reason and its measurement (D1 to D52) |
| [docs/plan.md](docs/plan.md) | Milestones, measured results, open items |
| [docs/standards.md](docs/standards.md) | The six engineering rules of the code |

[docs/README.md](docs/README.md) is the full index.

## Tests

Every kernel and every layer was compared with an independent reference before other code
was built on it: gguf-py for the file format and the dequantizers, llama.cpp for the
tokenizer, for the intermediate vectors of all 40 blocks, and for the logits.

```bash
make check
```

runs the suite (about 30 minutes; it needs the model files and, for the reference data, a
llama.cpp build that knows the architecture: two paths, given in `local.mk`). It covers the tokenizer, the chat template
and tool calls, the forward pass for one token and for batches, speculative decoding
against plain decoding, and the server, including about 45 malformed or hostile requests.
[docs/testing.md](docs/testing.md) lists every test with what it proves.

## Status and limits

The engine does what it was built for and runs as a service on its target server;
[docs/plan.md](docs/plan.md) lists the milestones and what is still open. By design it serves one model on one
machine, two requests at a time, on the loopback interface. Not implemented: `n`, `logprobs`, JSON schemas beyond the type of a value, images. The context is limited to 98,304 tokens. Details: [docs/usage.md](docs/usage.md#limits).

## How it was built

The engine was written with [Claude Code](https://claude.com/claude-code), working with
the owner of the server over two days: first a specification read from llama.cpp's
implementation of the architecture, then each layer checked against llama.cpp's own
intermediate results, then the speed work, one measured step at a time. The decisions
along the way, including the ones that were measured and rejected, are in
[docs/decisions.md](docs/decisions.md).

Thanks to the [llama.cpp](https://github.com/ggml-org/llama.cpp) project, whose code is
the reference this engine was checked against, and whose GGUF format it reads.

## License

[MIT](LICENSE), copyright 2026 Adil Hüsrev Tepe. The license covers the code and the
documents of this repository; the model file the engine reads is not part of it and has
its own terms.
