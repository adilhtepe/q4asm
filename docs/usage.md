# Using q4asm

Build: `make` in the directory of the Makefile (needs GNU `as` and `ld` only). The checks
need two paths, see [testing.md](testing.md#what-the-suite-needs).

The program finds the machine when it starts and takes the kernels, the threads and the
form of the weights that fit it; see [The machine](#the-machine) below.

For macOS 10.14: `make q4asm-macos` (on Linux), then
[machines/mbp2019.md](machines/mbp2019.md#on-the-macbook).

Model files: the two splits of Qwen4-35B-A3B-Uncensored-Heretic-UD-Q4_K_XL, given on every
command line as `<split 1> <split 2>`.

## The machine

    ./q4asm env

prints what the program found and what it takes from it. It takes no options: `env` must
be the first word. On a laptop with a Core Ultra 5
225H:

    processor: AVX2 and AVX-VNNI
    kernels:   vnni (kfile.inc)
    memory:    31574 MiB
    weights:   decided when a model is loaded, by its size
    nodes:     1
    threads:   12
    cpus:      0 1 2 3 4 5 6 7 8 9 10 11 12 13

The development server has AVX, two nodes and 128 GB. There it prints:

    processor: AVX
    kernels:   avx (qdot.s; kfile.inc for the K blocks if the experts stay in the file)
    memory:    128855 MiB
    weights:   decided when a model is loaded, by its size
    nodes:     2
    threads:   24
    cpus:      0 1 2 3 4 5 6 7 8 9 10 11 24 25 26 27 28 29 30 31 32 33 34 35 | 12 13 14 15 16 17 18 19 20 21 22 23 36 37 38 39 40 41 42 43 44 45 46 47

which is the order that was fixed in the source before.

| Line | What it is, and what follows |
|---|---|
| `processor` | The highest of AVX, AVX2, AVX2 and AVX-VNNI that the processor and the system support. Without AVX and F16C the program ends with a message |
| `kernels` | The kernels that go with it: `avx` are those of `src/qdot.s`, on Q8_0 rows and K blocks in private forms (where the experts stay in the file, the AVX kernels of `src/kfile.inc` for the K blocks); `avx2` and `vnni` are those of `src/kfile.inc`, on the weights in the order of the file. All give the same results, bit for bit, on this model. Two exceptions that it does not meet: a block of an activation with a NaN, an infinity or no value above 4e-37 is multiplied differently by `vpdpbusd`; and a stack of experts in Q8_0 (this model's are K types) is summed in another order when it stays in the file than when it is copied, so its last bits differ between the two. The timers that some commands print count Q8_0 rows in the order of the file as type 8, the rows of `qdot.s` as type 31 |
| `memory`, `weights` | The memory is what Linux tells with `sysinfo` and macOS with `hw.memsize`. When a model is loaded: with memory of 1.5 times the private copy of all weights (34 GiB for the 22.7 GiB of this model) and a use for the copy (the private K forms of the `avx` kernels, or a second memory node), every matrix is copied. Otherwise the expert stacks (20.4 GiB) stay in the mapped file and the copy is 2.3 GiB. With memory below the copy plus 4 GiB, the experts a pass has chosen are also read ahead (`madvise`) |
| `nodes` | 1, or 2 when the cpus lie on more than one memory node. With 2, the first half of the threads and of every matrix belongs to the first node |
| `threads` | The default of `-t`: the cores, without the second hardware thread of a core and without low-power cores (the cores of a Core Ultra that have no third-level cache), 48 at most |
| `cpus` | Thread i runs on the i-th cpu of this list; after a bar, the cpus of the second half of the threads. Only cpus the process may run on are used (`taskset`, control groups). On macOS threads are not pinned |

What the program does not adjust to, and does not announce: with two groups each takes half
the threads whatever its size, so a mask that leaves two cpus of one node and twelve of
the other puts seven threads on the two (give `-t`, or a mask within one node); nodes
after the first share the second half. On a system with more than 256 possible cpus
the cpus are not found: threads are not pinned and their number is the cores of one
package. On a processor without CPUID leaf 0xB every hardware thread counts as a core.
Where the system does not tell the memory, it counts as short. `q4asm env` shows each of
these.

Three variables of the environment are for tests and measurements:

| Variable | Effect |
|---|---|
| `Q4ASM_ISA=avx`, `avx2` or `vnni` | The kernels of that level instead of the highest. A level the processor does not have is refused |
| `Q4ASM_MEM=copy` or `file` | Every matrix in the private copy, or the expert stacks in the mapped file, whatever the memory |
| `Q4ASM_TEST=localize` | `test-linear` and `test-linear-at` place the weights as a model run does before they compute (tests T-ISA, T-KFILE) |

## Server

    ./q4asm serve <port> <split 1> <split 2>

`<port>` is a number from 1 to 65535. Anything else ends with `q4asm: the port of serve
must be a number from 1 to 65535`, before a file is opened. The server listens on
127.0.0.1 only. Start-up takes about 5 s (it copies 10.5 GB of weights into
memory placed for the two processor sockets), with `-P` 15 to 35 s (10.5 GB of lookup
tables more, read from the file). Two requests are served at a time
([D35](decisions.md#d35)); others wait in a queue.

| Route | Answer |
|---|---|
| `GET /health` | `{"status":"ok"}` |
| `GET /v1/models` | the one model, id `qwen4-35b-a3b` |
| `POST /v1/chat/completions` | OpenAI chat completion; `stream`, `tools`, `tool_choice`, `stop`, `response_format`, `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `min_p`, `seed`, `stream_options.include_usage`, `reasoning_effort`, `enable_thinking`, `chat_template_kwargs` are read; other fields are ignored |

Defaults when the request does not say: temperature 1.0, top_k 20, top_p 0.95, reasoning
off. The three numbers are constants of the engine. They equal `general.sampling.*` of the
model file, which the engine does not read: a file with other values changes nothing.
The `model` field of a request is not checked.

Each request prints one line on stderr: prompt tokens, how many came from the cache, the
times, tokens per second, and the drafts accepted so far; and a line more when it went
back to a kept conversation.

Connecting an agent framework: any client of the OpenAI chat API works. For OpenClaw, add
this provider under `models.providers` of `openclaw.json` and name
`q4asm/qwen4-35b-a3b` where a model is chosen:

    "q4asm": {
      "baseUrl": "http://127.0.0.1:8189/v1", "api": "openai-completions", "apiKey": "none",
      "timeoutSeconds": 1800,
      "models": [{"id": "qwen4-35b-a3b", "name": "Qwen4 35B-A3B on q4asm", "reasoning": true,
                  "input": ["text"], "contextWindow": 131072, "maxTokens": 8192,
                  "compat": {"supportsTools": true, "toolSchemaProfile": "llamacpp"}}]
    }

The development server's entry says `"reasoning": true` since 2026-12-16, with
`agents.defaults.thinkingDefault` set to `"low"` in the same file: the framework's
requests then carry `reasoning_effort` `low` ([D83](decisions.md#d83)). What that gains
and costs is in the server's record
([machines/dl360p.md](machines/dl360p.md#rules-for-working-on-this-machine)). Until then,
and in the trial below, the entry said `"reasoning": false`: the requests named no effort
and the model did not reason.

Tried on 2026-12-07 with OpenClaw 2026.12.4 in a state directory of its own
(`OPENCLAW_STATE_DIR`, `OPENCLAW_CONFIG_PATH`):
`openclaw agent --local` read a file with its tool and answered from it, two requests, the
second with 11585 of 11605 prompt tokens from the cache. The first request of a new
server processes OpenClaw's system prompt of about 11600 tokens, which took four to
five minutes in that trial; since [D75](decisions.md#d75) a prompt of 17327 tokens takes
174 s on the development server (99.5 tokens/s), so about two minutes are to be expected for
OpenClaw's (OpenClaw itself was not run again for this measurement).

**Requests that wait** ([D92](decisions.md#d92)). While the prompt of a request with
`"stream": true` is read, the server sends the head of the response and a chunk with an
empty `delta` after about 10 s, and another about every 10 s (it looks before every batch
of the prompt), so that a client that waits a limited time for the next byte does not give
up. These chunks carry the `id`, `created` and `model` of the later ones. A request without
`stream` gets nothing before its answer is complete. A request that waits in the queue gets
nothing either, nor does a stream while it lies there again because it let a short request
go first.

A request that begins like the one that is being read at that moment waits for it when that
saves 1,024 tokens or more of reading, and then goes on from a copy. The log says so:
`q4asm: went on from P tokens that were read for another request, after a wait of W ms`.
Those P tokens are in its `cached_tokens`.

A request whose client left while it was in the queue is not begun: `q4asm: a request that
waited was dropped, its client had left (N bytes)`. This is also the only line of a long
request that let a short one go first and whose client left before its next turn. The log
line of a long request that let short ones go first counts the time of its prompt from its
first start, with the pauses; its cached and shared tokens are those it found then.

### As a service

`deploy/install` installs q4asm as a systemd user service fitted to the machine (Python 3.9
or later, nothing else; [D94](decisions.md#d94)). It has run with stand-ins for systemd and,
as `plan`, on the development server; `apply` has not yet met a real systemd.

```bash
make
./deploy/install plan  --model /path/to/model.gguf    # shows everything, changes nothing
./deploy/install apply --model /path/to/model.gguf
./deploy/install status
./deploy/install rollback --restart
```

`plan` asks the binary what the machine has (`q4asm env`) and what the model holds
(`q4asm list`) and prints every choice with its reason: whether the lookup tables fit into
memory (`-P`), how many conversations are kept (`-c`), the file of `-k`, the two timeouts,
the unit's text and what would change. Most choices have a flag
(`deploy/install --help`); the time for a stop follows from the size of the file of `-k`. Of
a split model one file is enough, also behind a file of converted matrices. `-s gain` is
chosen only with `--draft-block` and a draft list on the `avx` kernels, where it was
measured; `-s code` and `-s hermes` only when they are named. Requests are not saved unless
`--save-requests` is given.

`apply` does what `plan` shows. It refuses when another q4asm runs, when the port is taken,
when a drop-in file replaces the unit's command line (also one that systemd has not loaded
yet), when the unit is masked, when the weights and the work memory do not fit into memory
(`--force-memory` overrides this), and when the disk cannot hold the file of even one
conversation twice. When only the planned conversations do not fit it warns and goes on. It has the engine read the files (`render`) before it touches the
unit, writes binary and draft list to `~/.local/lib/q4asm/releases/<hash>/`, keeps the unit
before, and waits for the server. A server that ends, or is not the new one, is taken back
by itself. One that is still loading when the time runs out is reported and left alone. A
service that runs is stopped only with `--restart`; without it `apply` writes the release
and prints the command to give. `rollback` puts the unit before back, byte for byte; a
second one returns. Every unit that is replaced also stays as
`~/.local/lib/q4asm/previous/<hash>.service`, so one written by hand is not lost after
several installations.

Each set of model, draft block and adapters gets a file of kept conversations of its own,
since the engine reads such a file only with the files it was written with. The installer
does not take over an older file (`plan` names the one in use; `--kept-file` goes on with
it) and deletes neither such files nor old releases. There is no command that uninstalls:
`systemctl --user disable --now q4asm` ends the service. Its state is `systemctl --user
status q4asm`, its log `journalctl --user -u q4asm`. It runs without a login only with
`loginctl enable-linger`, which `plan` tells when it is off.

| Exit status | Meaning |
|---|---|
| 0 | done |
| 1 | `apply`, `rollback`: the new server failed and the unit before is back; `status`: no answer |
| 2 | wrong usage |
| 3 | refused, nothing changed but for the installer's lock file (`plan`: `apply` would refuse) |
| 4 | the engine does not take the files, a file could not be written, or it was interrupted; service and unit untouched |
| 5 | no answer in time, the process lives; nothing was undone |
| 6 | the way back failed, or a change of the unit was cut off (`status` shows what is in place) |

`deploy/q4asm.service` is an example of such a unit, to be filled in by hand. The server
uses no processor time between requests. Two q4asm servers at once do not fit the memory of
the first processor socket of the development server and both get slower.

<a id="options-before-the-command-in-this-order"></a>

## Options (before the command, in any order)

Since 2026-12-25 ([D90](decisions.md#d90)) the options may stand in any order. The first
word that is no option is the command. Each option may stand once; `--lora` and
`--lora-scaled` as often as there are adapters, eight in all. The program ends with the
usage text and exit status 1 when an option is given twice, has no value or no command
behind it, or has a value it does not take: no number, a number with something behind it,
or one outside the limits. A thread count outside its limits and a ninth adapter have
messages of their own. `q4asm` without a command prints that text, which names every
command and every option of this page.

| Option | Meaning | Default |
|---|---|---|
| `-t <n>` | threads, 1 to 48; 0 or a count from 49 to 4,294,967,295 ends with `q4asm: thread count must be 1 to 48`, a larger number with the usage text | one per core that is not a low-power core: 24 on the development server ([The machine](#the-machine)) |
| `-b <n>` | tokens per batch for `fwd` and `bench-mv`, 1 to 128; activations of `test-linear` and `test-linear-at` (several: the product with all of them, then one product for each) | 1 |
| `-s <n>` | most MTP drafts per round (up to 3; the third only while first drafts are mostly right, [D42](decisions.md#d42)); 0 turns speculative decoding off. `-s 4`: up to four, with thresholds of their own, and a new copy of two drafts. `-s auto`: the thresholds and the depth (up to 8) follow the share of rounds whose first draft was right, and the draft head follows the answer's tokens too ([D81](decisions.md#d81)). `-s gain`: on top of that, a draft joins a round while the share of such drafts that are right, read from a table by depth and probability, is worth what its position adds to the pass (up to 8 a round, 15 while the text follows an earlier place), and a copy is checked by the draft head until it has held for 16 tokens ([D84](decisions.md#d84)). The values of both were measured with `-M` and `-F` on the server the engine was written for. The text is the same with every value | 3 |
| `-s code` | LoRA coding variant of `-s gain`. With an active adapter and temperature 0, multiply the draft admission cost threshold by 1.15 and the next-step threshold by 0.78. This profile uses a built-in confidence table fitted to the rejection-ep1 adapter. For chat, a Rust, Go/Golang or JavaScript hint in the latest user message primes the existing dynamic draft rows when available. The verifier still uses the complete vocabulary. Other temperatures and runs without an adapter use the original gain thresholds. | off |
| `-s hermes` | Same drafting policy as `-s code`. For a chat request with explicit top-level `reasoning_effort` set to `"none"` and thinking disabled, an omitted numeric temperature defaults to 0. Explicit numeric temperatures and requests with other efforts retain normal sampling. | off |
| `-q <6, 5 or 4>` | experimental and lossy: store the Q8_0 tensors with that many bits | off |
| `-l` | dump files hold the logits only | off |
| `-k <file>` | `serve`: when the server is told to end (SIGTERM, SIGINT) it writes the conversations it keeps to this file, and reads them at the next start. When no chat request ran since the start, or since `-K` wrote the file, it is not written again and the log says so | off |
| `-K <seconds>` | `serve`, with `-k`: also write the file when no connection came for that long after a request, so that a server that is killed or crashes loses only what came after. At most 2,147,483 (the server waits in milliseconds, in 31 bits) | off |
| `-c <n>` | `serve`: how many conversations are kept besides the current one, 1 to 16. Memory is taken as they are used, about 2.2 GB for one of 48,000 tokens, and the file of `-k` grows with them ([D93](decisions.md#d93)) | 4 |
| `-M <file>` | take the draft block (the tensors `blk.40.*`) from this GGUF file instead of from the model; the text is the same, only the drafts change ([D39](decisions.md#d39)); when the file has the key `q4asm.gain.cal`, its 52 numbers are the table of `-s gain` for that block ([D85](decisions.md#d85)) | the model's own |
| `-F <file>` | token ids the draft head covers first: the numbers in the file, in order; the rest of its 32,768 rows are the lowest ids not listed. The text is the same, only the drafts change ([D41](decisions.md#d41)) | the first 32,768 ids |
| `-L <directory>` | `serve`: every chat request is saved to the directory (which must exist) in two files named by the wall clock in milliseconds: `<ms>.json`, the request document as it came, and `<ms>.ids`, the token ids of its prompt (a little-endian u32 each). The files are readable by their owner only; nothing deletes them. A file that cannot be written is named on stderr and the request goes on | off |
| `-P` | the two lookup tables (token embeddings and the n-gram table, 10.5 GB) are copied into private memory at start. A token reads 17 of their rows from the mapped file; where that file is not wholly in the page cache (it rarely is: the rows are random and read once), and most of all on a filesystem with large or compressed records, a row costs up to a millisecond. With the copy no request waits for the disk ([D54](decisions.md#d54)) | off |
| `-G` | the sampler without its short cuts ([D63](decisions.md#d63)): every logit is compared alone and, under a grammar, every token is put to the grammar's reader. The answers are the same; the test suite uses it to check that | off |
| `--lora <file>` | Load a Qwen4 GGUF LoRA adapter at scale 1. Up to eight adapters, applied in the order in which they are given; other options may stand between them. | off |
| `--lora-scaled <file> <scale>` | Load a Qwen4 GGUF LoRA with an explicit finite multiplier (including negative or zero). Repeat alongside `--lora`. | off |

LoRA adapters are loaded at startup and must target tensors in the same base model.
A and B may use F16, BF16 or F32, with ranks from 1 through 8192. The effective
coefficient is the CLI scale times alpha/rank when alpha is present and nonzero,
or the CLI scale alone otherwise. The coefficient multiplies the result of B(Ax).

All model matrix products, including the MoE router, the individual routed expert
matrices, shared experts, hyper-connection, attention, indexer, PLE, MTP, and output
head, share this implementation. The draft head takes its adapter rows from the
same dynamic token ID maps as its base weights. Embedding and PLE n-gram tables use
the lookup form of GGUF LoRA. Depthwise SSM and PLE convolutions materialize only
their small updated weights at startup. Unsupported targets, missing pairs and
incompatible dimensions are errors. The packed base matrices keep their original
quantization, while mapped adapter matrices are read in their stored precision.

Example with two adapters:

```sh
./q4asm -s gain --lora first.gguf --lora-scaled second.gguf 0.5 serve 8189 model-00001-of-00002.gguf model-00002-of-00002.gguf
```

The kept-conversation identity includes the ordered adapter files and scales. Use a
separate `-k` path when serving another adapter combination.


`python3 tools/ids_text.py <model.gguf> <a.ids> [<from> [<to>]]` prints the text of saved
token ids; with a second `.ids` file in place of the range it prints how many tokens the two
prompts share and the text on both sides of where they part.
`python3 tools/replay.py prep|run|sample|prompt <port> [<directory> [<count> [<list>]]]` sends the saved
requests that end a conversation to a test server again: `prep` to compute their state
once into a `-k` file; then, on any build started with that file, `run` to time 200 new
tokens in each of those contexts at temperature 0, `sample` the same with the sampling
the requests ask for and the seeds 1 to 4 (it prints a hash of every answer, which must
not differ between builds), and `prompt` to time a new message of 5,000 characters at
the end of each conversation. The tool takes the `<count>` shortest conversation ends
of the directory (3); a server that still saves requests there changes that choice, so
`prep` writes the names it chose to `<list>` and the other modes read them from it.

The draft block that Qwen updated on 2026-12-07 proposes better drafts than the one in the
model files of that week: 6 to 7% more tokens per second on new text, the same on text
that repeats. Unsloth publishes it as `MTP/mtp-Qwen4-35B-A3B-Q5_K.gguf` (1,685,523,936
bytes, sha256 `b35fce58d49dcfea1d8eb4907b2a7791d4fed3de5f309113b95b81613ca590dc`), with the same weight formats as the old block, so a
draft costs what it cost before; `-M` takes only its block 40 and keeps the model's
embeddings and output layer. A file of kept conversations (`-k`) written with another draft
block is not read (the block's keys are part of a conversation's state).

The table of `-s gain` belongs to the draft block it was counted on. A file with another block
can bring its own as the key `q4asm.gain.cal`: an array of 52 float32, the share of drafts
that are right in four rows (depth 1, 2, 3, and 4 or deeper) of thirteen classes of the
probability the head gives. Every command that loads the file then prints `q4asm: the draft
block's file brings the table of -s gain`; without the key, or with a key of another form, the
engine's table is used. The key is read from the file of `-M` only
([D85](decisions.md#d85)).

The draft head scores 32,768 of the 248,320 tokens ([D86](decisions.md#d86); 65,536 before). More than
40% of the tokens of Turkish prose lie above the lowest ids, so without a list
a Turkish answer gets a draft for little more than half of its tokens.
`data/draft-ids.txt` lists 24,313 tokens, two lists taken in turn: the 8,426 tokens of a mixed text (the
answers of the server to the 28 prompts of `data/draft-prompts.json`, Turkish, English and code, and ten
articles of the Turkish Wikipedia), and the tokens of the server's answers to the synthetic requests the
block of [D85](decisions.md#d85) was trained on, the most frequent first. The order counts: the first
14,336 are in the part of the head that every draft step computes. The first list alone gave Turkish prose
9% more tokens per second when it came, with code and English where they were. Whatever the list, the server gives the last 2,048 rows to
the tokens of the prompts it receives that the head does not hold, so the names and
words of a conversation can be drafted in its answers ([D57](decisions.md#d57)). `-F` does not change what a conversation keeps, so a file of
kept conversations stays valid. Another list can be made from other texts with
`python3 tools/draft_ids.py ./q4asm <model files> -- <text files> > ids.txt`.

## Converting BF16 matrices to Q8_0

Some model files hold the matrices of the hyper-connections and of the state-space part in
BF16. The engine multiplies BF16 with its float kernel; Q8_0 rows whose length is a multiple
of 256 go through the faster integer kernel. `tools/q8_convert.py` (Python with NumPy)
converts them ([D95](decisions.md#d95)):

```bash
python3 tools/q8_convert.py plan MODEL...              # what would change, sizes, errors; writes nothing
python3 tools/q8_convert.py write OVERLAY MODEL...     # a small file with the converted matrices alone
./q4asm serve 8189 OVERLAY MODEL...                    # the overlay goes BEFORE the model
python3 tools/q8_convert.py verify OVERLAY MODEL...
```

The engine takes the first tensor of a name, so an overlay behind the model changes no
result, and no message says so. MODEL... are all files of a split model, in their order.
`--whole` writes a complete model instead (of a split model every file, as
`OUT-00001-of-0000N.gguf`); `--floats` converts F16 and F32 matrices too; `write
--max-error P` refuses a matrix with a relative error above P per cent (2). The tool replaces
no file, writes to `NAME.part` and compares the result before it gets its name. A file with
a key or a tensor that is there twice is refused.

With an overlay the original matrices are still copied into memory when the model is loaded,
though no product reads them, and they count when the engine decides whether the memory is
enough for a copy of the experts; a whole file avoids both. With `-M` the draft block comes
from the file of `-M`, whatever the overlay holds. `-q` stores Q8_0 matrices in fewer bits,
the converted ones too. Another overlay, or one written again, makes the server read kept
conversations anew, as another model file does.

The conversion loses precision. What was measured and tested is in
[machines/dl360p.md](machines/dl360p.md#the-served-model-since-2026-12-25), for one model
and one machine; on AVX2, AVX-VNNI and ARM the gain has not been measured.

## Other commands

| Command | Use |
|---|---|
| `tokenize <text> <files>` | token ids of a text |
| `gen2 <n> <text A> <text B> <files>` | n greedy tokens after each of two prompts, both sequences in one pass; `gen2s` the same with a pass for each (tests) |
| `gen <n> <text> <files>` | n greedy tokens after a raw prompt (no chat template), then draft counts, a checksum of the state, and timers |
| `fwd <dump or -> <id,id,..> <files>` | run token ids, print the argmax per position and timers |
| `fwd-route <dump or -> <ids> <experts> <files>` | as `fwd` with the experts forced (tests) |
| `render <request file> <files>` | the prompt a chat request becomes, as text (tests) |
| `toolcall <request file> <text file> <files>` | the `tool_calls` element for a tool-call text of the model (tests) |
| `[-b N] bench-mv <tensor> <n> <files>` | the product of every tensor with the shape and type of the named one, n rounds, then the timers: bytes and cycles per element type (speed work); with `-b N` each product has N activations, as in a batch of N tokens |
| `list`, `dequant`, `test-linear`, `test-exp` | checks of the early milestones |
| `test-math <file of f32>` | the functions of `math2.s` and `vec.s` on the numbers of a file (at least 40), as raw f32; the order is above the command in `main.s` (T-MATH) |
| `test-linear-at <tensor> <first> <count> <files>` | deterministic product for a partial row range in one matrix/expert, including LoRA |
| `test-lookup <tensor> <row> <files>` | a dequantized embedding row, including LoRA |

The numbers behind a command (`gen <n>`, `dequant <tensor> <max>`) are read less strictly
than those of the options: up to the first character that is no digit. The port of `serve`
is the exception.

## What the program refuses

A failure ends the program with a message on standard error and exit status 1. The message
has `q4asm: ` in front; when the model lacks a tensor or a tensor has another shape than
the engine's, the name of the tensor comes before that. A server that listens answers a
bad request with an HTTP error instead and goes on. The messages a model file or the output can cause since
[D90](decisions.md#d90):

| When | Message |
|---|---|
| The metadata of the file states another number than the engine is built for. 38 keys are compared when the model is loaded for a pass (`general.architecture` and 37 under `qwen4exp.`: widths, counts of heads, experts and blocks, the constants of rope and of the n-gram embedding) | `q4asm: the model file has qwen4exp.block_count = 42, this engine is built for 41`, with the key and the two values |
| A value of those keys has a type or a length the engine does not read | `... has qwen4exp.block_count of GGUF type 8, a type this engine does not read for it`; `... with 3 values, this engine is built for 4` |
| A tensor has a dimension of 0 | `q4asm: a tensor of the model file has a dimension of 0` |
| The vocabulary lacks one of the 256 bytes: a text with that byte would lose it | `q4asm: the vocabulary of the model file has no token for one of the 256 bytes` |
| The list of tokens or of merges is empty | `q4asm: tokenizer.ggml.tokens of the model file is empty`, or `tokenizer.ggml.merges` |
| Standard output cannot be written (a full disk; a closed pipe where SIGPIPE is ignored) | `q4asm: cannot write to standard output` |

A key that the file does not have is not checked. `context_length` and
`general.sampling.*` are not compared.

Output is written whole or the run fails: a short write is continued, and one that a
signal interrupted is made again. In an ordinary shell a closed pipe (`q4asm list ... |
head -1`) ends the program with the signal SIGPIPE, status 141, without a message. The
command `serve` is the exception: it goes on without the lines it cannot write, so a full
disk or a journal that restarts does not end it.

## Limits

- Context 131,072 tokens ([D82](decisions.md#d82)). The memory for the attention caches
  grows with the context (about 22 KB per token, 2.9 GB for a conversation that fills
  it).
- A request is at most 16 MiB, its prompt at most 4 MiB of text ([D15](decisions.md#d15)).
  Errors: 400 (not a valid JSON object, no `messages` array, prompt too long), 411 (POST
  without `Content-Length`), 413 (too large), 404.
- A piece of text without any break is tokenized as one whatever its length, which takes
  time: one piece of 1 MiB of random lower-case letters 3.2 s, one of 4 MiB 17 s (one
  thread, measured on the laptop on 2026-12-25 with a file that holds only the model's
  tokenizer, [D90](decisions.md#d90)). Such a piece in a request holds the server for
  that time. Above 65,536 bytes it also needs 9 bytes of memory for each of its bytes;
  when the system refuses them the program ends with "out of memory", the server too.
  Text with breaks is not affected.
- A prompt that does not continue the previous one goes back to the last state checkpoint
  inside the common part (one every 256 tokens of a prompt and one at its end, the 16 most
  recent are kept), else to the start. The same prompt again costs nothing.
- Up to four conversations besides the current one (`-c`: 1 to 16) are kept with all they have in the
  model ([D25](decisions.md#d25)): a prompt that continues one of them brings it back and
  processes only what is new. A kept conversation of 48,000 tokens holds about 2.2 GB;
  leaving one of 65,000 tokens for another of that size takes less than half a second
  ([D58](decisions.md#d58)). When every place is taken, the oldest one below 4,096 tokens
  gives way, and the oldest of all when there is none. One that comes back changes places
  with the current one ([D93](decisions.md#d93)).
  With `-k <file>` they outlive the server: it writes them to the file when it gets
  SIGTERM or SIGINT (a request that is running ends as if its client had left) and reads
  them at the next start. A file written for other model files or by a build with another
  state layout is not used, nor one written with another value of `-q`. Of a file with more
  conversations than `-c` allows the newest are read; a build from before `-c` refuses a
  file with more than five. With `-K <seconds>` it also writes the file whenever it has
  been idle that long after a request ([D30](decisions.md#d30)); then a server that was
  killed or crashed starts with the conversations of that moment. Without `-K` it
  starts with those of its last orderly end, without `-k` empty.
  Beside the places of `-c` there is a spare one. `-k` writes the current conversation from
  it, a copy from a request that is being read ([D92](decisions.md#d92)) goes through it,
  and it takes a kept conversation that comes back while every place is taken. So without
  `-k` too one conversation more than `-c` says can hold memory.
  The snapshot also stores up to 1,048,576 generated token IDs across requests
  for n-gram proposals. These IDs can reveal response content. Restrict access
  to the file and use separate servers for different trust domains. On startup
  the server rebuilds the index after validating the optional trailer. Legacy
  snapshots start with an empty index.
- With `-s hermes`, LoRA and greedy decoding, the MTP continuation threshold
  blends the existing confidence threshold with measured marginal cost. Each
  request tracks draft and verification times by chain length using TSC ticks.
  The initial cost estimates were measured on a 2.7 GHz TSC host.
- When the client closes the connection, the request stops (llama.cpp does the same).
- Two requests are computed at a time, their tokens in one pass when both generate
  ([D35](decisions.md#d35)); each gets the text it gets alone, at about 60% of the speed
  it has alone. `/health` and `/v1/models` are always answered, and up to eight further
  chat requests wait in the server.
- `stop` takes up to four strings of less than 256 bytes; `tool_choice` takes `auto`,
  `none`, `required` or a named function ([D29](decisions.md#d29)); tool calls are
  sampled under the grammar of the tool list as in llama.cpp, with the types of the
  values checked but not the schema inside them ([D37](decisions.md#d37));
  `parallel_tool_calls: false` allows one call.
- `response_format` of type `json_object` makes the answer one JSON object; `json_schema`
  does the same, the schema is not enforced ([D33](decisions.md#d33)).
- The model reasons before it answers when the request asks for it
  ([D83](decisions.md#d83)): `reasoning_effort` with `xhigh`, `high`, `low` or `off`, the
  names of the model's template (`medium` counts as `high`, `minimal` as `low`, `none`
  as `off`, `max` and `ultra` as `xhigh`), or `enable_thinking` (`false` is off, `true` is `high` unless an effort
  other than `off` is named). Hermes Agent may also send a `reasoning` object with
  `effort` and `enabled`. This is read first, top-level settings next, and
  `chat_template_kwargs` last. The
  reasoning comes back as `reasoning_content` of the message, in a stream as deltas of
  that name before the content, without the `<think>` tags and without white space at
  its ends; `max_tokens` and the usage count its tokens. A request that forces a tool
  call (`tool_choice` `required` or a named function) or a JSON answer gets no
  reasoning. An assistant message of the prompt may carry `reasoning_content` (or
  `reasoning`): the template puts it back in front of that message's content. A client
  that sends the reasoning back keeps the prompt cache of the conversation; one that
  drops it has the answer before each turn processed again.
- `n`, `logprobs` and image parts are not implemented.
