# q4asm

> **Branch `laptop`, as put on `main` of 2026-12-20 on 2026-12-24.** This is `main` plus a
> port to one laptop (Intel Core Ultra 5 225H, 32 GB): what differs in the source and why,
> the machine as the system reports it, and what has been checked are in
> [docs/machine.md](docs/machine.md). **`make check` has not been run on this state:** it
> was put together where neither the model nor the laptop was at hand. What is said below
> about speed and hardware is about the server `main` was written for.
>
> **Also here: the start of an AArch64 port** (`a64/`), begun on 2026-12-24 for an ARM
> server. It reads model files, dequantizes every element type, has the vector functions,
> a thread pool, the product of a matrix with a vector (with integer kernels for the
> rows of the model file), LoRA adapters and the tokenizer; it does not run the model yet. Plan, conventions and what is checked: [docs/arm64.md](docs/arm64.md).

**An inference engine and OpenAI-compatible server for one language model on one machine,
written entirely in x86-64 assembly.**

q4asm runs Qwen4-35B-A3B (a 35-billion-parameter mixture-of-experts model, GGUF
architecture `qwen4exp`) on a two-socket Xeon server from 2013. It is 19,000 lines of GNU
assembler, links to nothing, and builds into a static binary of 185 KB. On that server it
generates text 1.5 to 2 times as fast as llama.cpp does with the same model file, and
produces text of the same quality.

![From a chat request to the two processor sockets](docs/img/overview.svg)

## Why it exists

As the owner of an HPE ProLiant DL360p Gen8 server, I wanted an engine written for exactly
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
tables in memory) text the server never saw runs at these speeds too; without it the
first contact was 12 to 38% slower on this server ([D54](docs/decisions.md#d54)). The llama.cpp server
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
pass. After every pass the draft head proposes the next tokens (up to three, up to eight
with `-s auto` while its drafts are mostly right); the following pass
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
| [`dl360p`](https://github.com/adilhtepe/q4asm/tree/dl360p) | `main` plus the complete record of the machine the engine was written and measured on (an HP ProLiant DL360p Gen8): its hardware as the system reports it, memory modules and cache geometry, kernel settings, tool versions, where the model and the reference build are, the services and the rules for working next to them, and a table of every constant in the source that was chosen by a measurement there. Start at [`docs/machine.md`](https://github.com/adilhtepe/q4asm/blob/dl360p/docs/machine.md). |
| [`laptop`](https://github.com/adilhtepe/q4asm/tree/laptop) | A port to one laptop (Intel Core Ultra 5 225H, 32 GB, Arc 130T integrated GPU): `main` at `d279755` (2026-12-20) plus the port, put on that state on 2026-12-24 and not yet checked with the model there. The CPU engine leaves the expert weights in the mapped file (their 20 GiB copy does not fit beside a desktop in 32 GB), reads them with kernels of their own for the form they have in the file (`src/qdotf.s`, AVX2), pins its threads to the P and E cores by a table and runs 12 of them. The branch also holds `gpu/q4g`, a C host with OpenCL kernels (not assembly) that runs all 40 blocks of a prompt batch on the integrated GPU as one chain of kernels: 512 tokens in 1.40 s (365 tokens/s), the perplexity of the CPU engine within one standard error. Generation stays on the CPU: one token a pass on the GPU is about 5 tokens/s. A first design, the GPU taking a share of the rows of each product, was 30% slower and is kept, not built, in `gpu/first-design/`. Start at [`docs/machine.md`](docs/machine.md). |

The source code of `main` and `dl360p` is the same; `laptop` has kernels of its own for
the weights it does not copy, and the GPU program. The engine itself stays specific to its processor on `main` too: what that means, and what another machine would need, is in
[docs/hardware.md](docs/hardware.md).

## Repository layout

| Path | What is there |
|---|---|
| `src/` | The engine: 17 assembly files and their shared definitions (`defs.inc`); on this branch also `qdotf.s` |
| `a64/` | The AArch64 port, as far as it goes: assembly for GNU as, the files named as those of `src/` they follow |
| `gpu/` | This branch only: the program for the integrated GPU, and the first design of that work |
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
| [docs/decisions.md](docs/decisions.md) | Every decision with its reason and its measurement (D1 to D86) |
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
against plain decoding, the server, including about 45 malformed or hostile requests, and
29 damaged or hostile model files.
[docs/testing.md](docs/testing.md) lists every test with what it proves.

## Status and limits

The engine does what it was built for and runs as a service on its target server;
[docs/plan.md](docs/plan.md) lists the milestones and what is still open. By design it serves one model on one
machine, two requests at a time, on the loopback interface. Not implemented: `n`, `logprobs`, JSON schemas beyond the type of a value, images. The context is limited to 131,072 tokens. Details: [docs/usage.md](docs/usage.md#limits).

## How it was built

The engine was written with [Claude Code](https://claude.com/claude-code), working with
me over two days: first a specification read from llama.cpp's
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
