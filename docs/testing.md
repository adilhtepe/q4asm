# Testing

How it is known that 30,700 lines of assembly compute the same model as llama.cpp. This
page explains the approach. The table of test identities with their state is in
[agent-engineering.md](agent-engineering.md#verification), the acceptance criteria of the
forward pass and their measured results are in [plan.md](plan.md), and those files own
them.

## The rule

Every kernel and every layer is compared with an independent oracle before other code
depends on it ([R5](standards.md#r5)). The expected values never come from q4asm itself.

```mermaid
flowchart LR
    subgraph oracle [Independent references]
        py["gguf-py<br/>(the format's own reader)"]
        ll["llama.cpp<br/>(tests/ref.cpp, linked<br/>against its libraries)"]
        jj["jinja2<br/>(renders the chat template<br/>stored in the model file)"]
    end
    subgraph chain [What each one establishes]
        f["file reader, dequantizers"]
        t["tokenizer"]
        fw["forward pass: every intermediate<br/>vector of all 40 blocks, the logits"]
        c["chat template, tool calls"]
    end
    subgraph self [Then q4asm against itself]
        b["batches = single tokens,<br/>bit for bit"]
        s["speculative decoding =<br/>plain decoding, token for token"]
        srv["the server over HTTP"]
    end
    py --> f
    ll --> t
    ll --> fw
    jj --> c
    fw --> b --> s --> srv
```

The order matters. The single-token forward pass is tied to llama.cpp directly. Batches
are then tied to the single-token path, speculative decoding to plain decoding, and the
server to all of them, so every fast path leads back to the reference.

## What "the same as llama.cpp" can mean

Not identical bits. Both programs quantize activations and multiply in integers, but they
split their sums differently, and float sums depend on their order. llama.cpp does not
reproduce itself bit for bit between two batch sizes either ([D6](decisions.md#d6)).

So the forward pass is compared with tolerances that were fixed before the first
comparison: every intermediate vector within 5% in relative norm, the same eight experts
chosen in every block, the same most likely token at every position. Where a criterion
could only be met up to a near tie, the deviation is written down with its cause
([plan.md](plan.md)), and it was accepted.

The second line of evidence is statistical: on a 2600-token text the perplexity of q4asm
lies inside or next to the range of llama.cpp's own two results, and the two programs
agree on the most likely token about as often as llama.cpp agrees with itself.

Inside q4asm the standard is stricter. A batch must give the same logits **bit for bit**
as the tokens one at a time, and speculative decoding must give the same tokens and the
same state as plain decoding. Every change made for speed was held to that: the checksum
of the model state that `gen` prints did not change through any of the optimizations of
[performance.md](performance.md).

## The suite

```bash
make check-nomodel      # the checks that need no model
make check              # those first, then the checks with the model
```

Since 2026-12-25 ([D90](decisions.md#d90)) `make check` begins with `check-nomodel`: the
rows of the table from T-PLACE to T-MAKE, of T-ISA the part that needs no model, and
T-LIVE. Then it looks for the model and for the reference dumps of `make refs`, and
stops with a message when `MODEL` is not set or a dump is missing, before anything loads
the model. Then it runs the other rows and T-ISA as a whole. T-POOL is the one row that
`make check` does not run.

| Test | What it proves | Against |
|---|---|---|
| T-PLACE | The code of the Linux build lies where it is recorded, for the 18 files of `src/` that are not `z*.s` and not `src/main.s` and the three `zk_*.s` with kernels: the address of every code symbol, where the code of each file begins and how long it is, and in the twelve files with the kernels and the code measured around them where the instructions begin; the constants and variables have the recorded sizes and places within a page (`make check-place`). Not seen: data that moves inside one file, the code of `src/main.s` and of the other `z*.s` files, and code that moves between two symbols of one of the other nine files ([the rule](agent-engineering.md#environment)) | the recorded list `tests/place.txt` |
| T-ARGS | 225 checks of the command line. 137 lines must end with the whole usage text and exit status 1, never a signal: no command or an unknown one, an option without its value or without a command behind it, an option given twice, a value the option does not take, a command with a word too few. 33 must end with a message of their own: 0 or 49 threads, a port of `serve` outside 1 to 65535, a ninth adapter, a model file that does not exist. 51 complete lines must run, with the options in the order of [usage.md](usage.md) and in others; `env` must print its seven lines; and the usage text must name the commands and options of usage.md (`make check-args`). What an option does is not checked here | the usage text or the message; exit status 0 and the size of the command's output for the complete lines; the lists of commands and options in the test |
| T-GGUF | 148 model files. 43 are for the reader, the tokenizer's tables and the tensor shapes, one of them valid and 42 with one fault each: lengths, counts, offsets and sizes past the end of the file or wrapping, `general.alignment`, tensor types the engine does not read, a dimension of 0, data that is not whole blocks or not aligned or past the end, too many tokens or merges or none, a vocabulary without a token for every byte, strings past the byte pool, tensors of another shape. 105 are for the metadata: 64 state another number, type or length than the engine is built for, 41 must pass (the model's own keys, each of the 38 left out in turn, a number in another integer type). Each refused file must stop the program with its message and exit status 1, never a signal (`make check-gguf`; one file is sparse, 11.5 GB on paper) | the fault each file was written with |
| T-ABS | No instruction of any object of the build has a constant for the address of a memory operand. In Intel syntax GNU as makes such a load of the name of a constant that it does not know yet, where the number was meant; it assembles and links without a word and faults when it runs. The build of `84d3c8f` had one, in `src/chat.s` (`make check-abs`, on the objects of the Linux build and of the two macOS builds). Not found: a constant of the same file, defined behind the line, in code that follows data in `.text` with no named label between | the objects themselves, read with `nm` and `objdump`; the check first assembles six forms of the mistake and nine lines that are none, and must tell them apart |
| T-IO | What the program writes to standard output arrives whole, or the run ends with a message and exit status 1. `test-exp` and `list` over four files the test writes, in 25 cases: to a pipe, to `/dev/full`, to a pipe whose reader is gone (with SIGPIPE ignored; otherwise the signal ends the program), to a pipe of one page with the program stopped and continued inside its write, and with every second write interrupted (`make check-io`; `make check-a64` for the port). The interrupted writes need `strace`; without it the check says so and runs 21 cases. Not covered: the server, which goes on without the line ([usage.md](usage.md#what-the-program-refuses)) | the listing formed from what the test wrote; for `test-exp` the bytes of the plain run, whose values T-EXP checks |
| T-ISA | The kernels and the form of the weights are chosen when the program starts ([hardware.md](hardware.md#running-it-on-another-machine)); every choice the processor can run gives the same products (`make check-isa`; `make check-isa-file` runs the part on the written file alone, without the model). A file with one matrix of every integer type (Q8_0, Q4_K, Q5_K, Q6_K), four stacks of experts and a Q8_0 matrix whose rows are not whole blocks of 256, multiplied with each of AVX, AVX2 and AVX-VNNI kernels, with the weights copied and with the experts left in the file: within 2e-4 of the expected products, and the same bytes among the choices (the stack of Q8_0 experts among the choices with the same copy: [usage.md](usage.md#the-machine)). Then the logits of 48 tokens of the model with the kernels of each level and the experts in the file: the same bytes as with the machine's own choice. Not covered: the model with a private copy of every matrix, on a machine that does not choose it itself | NumPy: the blocks decoded as the GGML formats define them, the activation quantized as the engine quantizes it; q4asm with its own choice (which the tests below tie to llama.cpp) |
| T-HC | The hyper-connection mix computes the same with every level of kernels the processor has, for one token and for three; on a written file, called from a small program linked with the engine's objects (`make check-hc`). Not part of T-MACEMU | NumPy: the norm, the quantized activations, the products, silu and the sigmoid gate |
| T-STUB | Requests that wait at the server, over HTTP: fast requests answered byte for byte as before; the chunks of a stream while its prompt is read and while it waits; a long prompt that gives way (one head, one `created`, saved once by `-L`, its counts and its time); a queued request whose client left; two requests with the same beginning, also with either one cut, with a short request during the wait, with four kept conversations, when the reader gives way, and when a kept conversation has more than the reader; a mix of 120 requests; a stop during a wait. The real `chat.o`, `http.o`, `gen.o`, `fiber.o`, `zserve.o` and `zpark.o` with `tests/serve_stub.s` in the place of the model and the tokenizer (`make check-serve-stub`, 13 s on the development server). Not part of T-MACEMU. Not covered: the copy of the real caches, the file of kept conversations, a partial write inside an early chunk | the answers formed in Python from the protocol and from the stub's hash of every id and cache entry |
| T-KEEP | Which kept conversation gives way with 1, 2, 4 and 16 places, in named cases and in random orders of requests; the file of `-k` written, read with fewer and more places than it has conversations, cut and damaged, a length beyond the limit refused before its ids are read; the end of the server with nothing to write; the id with `-q`; the copy of the state; that `serve` and `hp_check` call the routines for the last two (`make check-keep`). Not part of T-MACEMU | the rules and the file format written again in Python; stand-ins for the model |
| T-LIST (written files) | The tensor table of two files the test writes: every element type a file may hold, one to four dimensions, metadata of every value type with arrays, a second file with another alignment (`make check-list`; `make check-a64` runs it and the files of T-GGUF that `list` and `tokenize` read on the AArch64 port) | the table gguf-py reads |
| T-DEQUANT (written file) | A file the test writes with a tensor of each of the eight element types, random blocks, any finite scale: the values of `q4asm dequant`, bit for bit, and the count rounded down to whole blocks (`make check-dequant`; `make check-a64` runs it on the AArch64 port) | gguf-py's dequantizer |
| T-EXP | The 18,001 values of `q4asm test-exp`, each within 1.5e-7 of the exponential (`make check-exp`); the AArch64 port must write the bits of the x86 engine (`make check-a64`) | NumPy's `exp` in double precision |
| T-MATH | The functions built on the exponential and the vector helpers of the forward pass (`q4asm test-math`: sigmoid, SiLU, softplus, sine and cosine, the vector forms, the RMS norm, rounding to half precision) on three files of values (between -30 and 30, tiny ones, ones beyond the bounds of the exponential), `make check-math`; the AArch64 port must write the bits of the x86 engine (`make check-a64`) | NumPy in double precision |
| T-LINEAR (written file) | The product of a matrix with a vector, `q4asm test-linear`, for matrices a test writes of the types that go through the float kernel (F32, F16, BF16, IQ4_NL): whole and in part, 1 to 4 threads, one activation and batches of 3 and 33, which must equal single products bit for bit (`make check-linear`); for the AArch64 port also the bits of the x86 engine, on an AArch64 machine their recorded checksum (`make check-a64`) | NumPy on the weights as gguf-py dequantizes them |
| T-POOL (not in `make check`: `make check-a64`) | The thread pool of the AArch64 port, which is not a translation of `src/thread.s`: `q4asm-a64 test-pool` with 1 to 64 threads | every row of 300 row jobs computed exactly once, every thread once in each of 200 jobs, and the work shared among the threads |
| T-KFILE | Products of Q4_K, Q5_K, Q6_K and Q8_0 rows read in the file's form, for a matrix, a matrix handed out in chunks and a stack of three, with 1 to 40 activations and 1, 2 and 4 threads. The x86 engine is run with the weights in the file's form (`Q4ASM_MEM=file`: the stacks stay in the mapped file, the K matrices are copied as they are) and the kernels of every level its processor has (AVX, AVX2, AVX-VNNI: `src/kfile.inc`), and for the Q8_0 rows also as it is; the AArch64 port as it is. A batch gives every activation the bits a single product gives it, and a product has the same bits with every thread count, every level and in both builds; the outputs have a recorded checksum (`make check-kfile`, `make check-a64`). Where the x86 engine places Q8_0 rows it sums them in another order: those products are compared with the oracle, with single products and among the levels | NumPy on the weights as gguf-py dequantizes them, with the activation quantized as the kernels define it |
| T-LORA | GGUF adapters (F16, F32, BF16; any rank; stacked and scaled; expert row ranges, embedding lookups, convolution weights; batches of 2 to 40 activations as single products; invalid pairs refused), `make check-lora`; `make check-a64` runs it for the AArch64 port and asks for the bits of the x86 engine | independent NumPy calculations |
| T-TOKFILE | The tokenizer on a vocabulary the test writes and 86 texts, without the model: the 256 bytes, learned merges, whole words, contractions, runs of digits, keys that share a hash slot (two that are both in the table, in each way two entries can differ, and one that is not there beside one that is), characters of every class and length, also at the end of the text, pieces of up to 131,000 bytes with merges over the 65,536th (the engine's own tables hold 65,536 symbols), bytes that are no UTF-8; and the same vocabulary without one of the bytes, three times, which must be refused; both builds (`make check-tokfile` for the x86 engine, `make check-a64` for both) | A tokenizer in Python written from the pre-tokenizer's expression and the definition of BPE, for the 81 texts that are UTF-8; for the five that are not, and for all, the recorded checksum of the x86 engine's ids, and in `make check-a64` on an x86-64 machine that engine beside the port |
| T-Q8CONVERT | The converter `tools/q8_convert.py` on files the test writes and reads with a reader of its own: every converted block; matrices written with two, three and four dimensions; the engine's `list`, `dequant` and `test-linear` with the overlay before the model, behind it and with the whole converted file; the keys of the overlay, split files, three alignments, files with one fault each for `verify`, and what `write` must refuse (`make check-q8convert`) | a calculation in exact fractions and gguf-py's quantizer; NumPy for the products |
| T-MACHO | `q4asm-macos` has the form that the loader of macOS 10.14 asks of a static executable, and holds the segments of the ELF file it was made from, with their bytes (`make check-macho`; it fails where `llvm-objdump` is not installed) | `llvm-objdump`, and the rules read from the kernel's sources ([machines/mbp2019.md](machines/mbp2019.md#what-is-verified)); `nm` and `readelf` on the ELF file |
| T-MACEMU, without the model | The macOS build's engine on Linux, with a stand-in for the macOS kernel, passes thirteen checks of this table: T-ARGS, T-GGUF, T-LIST, T-DEQUANT, T-EXP, T-MATH, T-LINEAR, T-LORA, T-KFILE, T-TOKFILE, T-Q8CONVERT, T-ISA on the written file and T-IO (`make check-macemu`) | what those checks compare with |
| T-MACENV | The Linux build finds the memory of the machine, and the macOS build asks its system for it: `q4asm env` of both (`make check-macenv`) | the C library's `sysconf`; for the macOS build the 8 GiB the stand-in answers |
| T-INSTALL | `deploy/install`: the choices for a machine and a model; that `plan` and every refusal change nothing; installing, a new server that fails, units written by hand, output nobody reads, two runs at once, going back byte for byte, an installer that is gone at any of its renames (`make check-install`). It shows the commands that are given, not that systemd takes the unit | numbers worked out by hand, a second calculation of the file's name and header, constants read from `src/`; stand-ins for systemctl, loginctl, journalctl and the engine; for options and listing the program itself |
| T-MAKE | The check targets of the Makefile keep to their promises: every check is in `make check` but `check-ctx` and `check-a64`; those without the model are all in `check-nomodel` and, where they are given the program, in `check-macemu`; `make check` asks for the model, the dumps and the llama.cpp tree before a check loads the model; no check ignores a failure or runs nothing, and every script of a check is run by a target or named as left out; `check-fwd` stops when a reference dump is missing; the recorded checksums of T-EXP, T-MATH and T-LINEAR are what the engine writes (`make check-make`) | what `make -n` and `make -p` say of the Makefile |
| T-TOK | The tokenizer on 34 texts: Turkish, code, white space, numbers, CJK, emoji, long pieces without a break, three of them beyond 65,536 bytes (`make check-tok`). | llama.cpp's tokenizer |
| T-CHAT | The prompt that 33 chat requests become, among them every way a request names a reasoning effort ([D83](decisions.md#d83)); which of 67 tool-call parameter values are sent as JSON (`make check-chat`) | the model file's own template rendered by jinja2; llama.cpp's parsing rule |
| T-FWD1 | One token: the intermediate vectors of all 40 blocks and the logits (`make check-fwd`, as the three rows below) | llama.cpp node dumps |
| T-FWD5 | Five tokens with state, the experts forced to llama.cpp's choice (`make check-fwd`) | llama.cpp node dumps |
| T-FWD5B | The same five tokens as one batch (`make check-fwd`) | llama.cpp node dumps |
| T-FWD5F | Five tokens, free choice of experts: the most likely token (`make check-fwd`) | llama.cpp logits |
| T-BATCH | 48 tokens one at a time, 5 at a time, 16 at a time and all at once, and 100 tokens one at a time, in a full batch of 64 and one of 36, and in one batch, and 16 at a time with the lookup tables copied (`-P`): identical logits, compared byte by byte (`make check-batch`) | q4asm one token at a time |
| T-TWO | Two sequences in one pass (`gen2`, the batch layout of [D34](decisions.md#d34)): the prompts and then the generation of two texts in passes for both, against a pass for each in turn (`gen2s`) and against `gen` for each text: the same ids and the same checksums of both states, three pairs of texts (`make check-two`) | q4asm with one sequence and without drafts: the ids of `-s 0 gen` for each text |
| T-SPEC | Greedy generation with 1, 2, 3 and 4 drafts per round, with `-s auto` and with `-s gain` against none (`make check-spec`), seven prompts, one beyond 2051 tokens: tokens, later logits, attention keys; with `MTP` set (`local.mk`), each prompt also with the draft block of that file (`-M`) and 3 drafts a round; and each prompt with the draft head on the rows of `data/draft-ids.txt` (`-F`) with `-s 3`, `-s 4`, `-s auto` ([D81](decisions.md#d81)) and `-s gain` ([D84](decisions.md#d84)). `gen` gives its prompt to `mtp_follow` as the server does ([D57](decisions.md#d57)), so the last prompt's drafts come from a head that has taken up rows. With `MTP` set, each prompt also runs `-s gain` with a copy of that file that carries a table of 52 zeros (the key `q4asm.gain.cal`, [D85](decisions.md#d85)): the engine says that the file brings the table, the tokens are those of plain decoding, and over the prompts fewer drafts are made than with the table in use otherwise; a copy with 51 numbers and one with 52 integers are left aside (one prompt each; with a file that has no table of its own, the drafts must be those of the engine's table and not those of the zeros) | q4asm without drafts |
| T-SRV | The server (`make check-srv`): routes, streaming against non-streaming, limits, seeds, UTF-8 (also an answer in which the model breaks a character), tool calls, reasoning on request (beside the content, streamed before it, cut by `max_tokens`, sent back in the next turn, before a tool call), `tool_choice`, stop strings, `response_format`, tool calls under the grammar of the tool list (unknown function, waived parameter, `parallel_tool_calls`), the prompt cache and its checkpoints (a new conversation that shares the system prompt of a long one, and a third that goes back to the pinned checkpoint where the second parted; a request that goes back four turns; a request whose end changes twice), two conversations in turn (the one that was left comes back from where it was and answers as if it had not been left), a second connection during a long prompt (health answers, a short request goes first), two and three requests at a time (the texts they give alone), a kill after the idle server wrote its file (`-K`) and a restart (SIGTERM, start again: the conversation comes back from the file of `-k` with the same answer), the requests saved by `-L` (the document as it was sent, the token ids of its prompt), seven sampled requests with and without tools whose answers must be the same from a server started with `-G` (the sampler without its short cuts, [D63](decisions.md#d63)), and about 45 malformed or hostile requests after which it must still answer | the protocol; the server against itself (a stream against the answer in one piece, the answer after a restart against the one before, `-G` against the short cuts, a request beside others against the same request alone); in some cases the answer expected from the model. Every request also passes its prompt to `mtp_follow` ([D57](decisions.md#d57)) |
| T-AGAIN | A request asked again, of a server with each of `-s 0`, `-s 3`, `-s auto` and `-s gain`: two requests twice at temperature 0, the two answers the same and those of `-s 0`, and with the draft options at least half of the 120 tokens of the second answer accepted drafts (the copy from what the server generated before, which `gen` cannot reach); skipped without `MTP` (`make check-again`) | q4asm without drafts (which T-FWD* tie to llama.cpp) |
| T-LIVE | The benchmark of requests that arrive while others run (`tests/bench_live.py`, [D88](decisions.md#d88)) measures what it says: `make check-live` runs its `selftest`, which needs no model: the arrivals (the same for a seed, exponential gaps at the rate), percentiles and the interval of a mean on known values, the share of the two kinds of request for every seed, the lines of a stream, four requests against a stand-in for the server (a good stream, a refusal, a line that is not the format, a stream without usage) each sent at its moment, the key of a run and which rows count, the options that are refused, the table from rows written by hand, and a file with lines cut off. With each of 24 errors put into the file it fails | values worked out by hand and written into the test (percentiles, intervals, lines of the table), and a stand-in for the server that the test starts; q4asm is not run |

The one time this page has given for the suite is of 2026-12-08: about 30 minutes on the
development server, most of it T-SPEC and T-SRV, which generate text. What else the
machine ran then is not on record. `make check` then ran T-TOK, T-CHAT, T-FWD*, T-BATCH,
T-SPEC and T-SRV. Not in that time: what T-TOK, T-CHAT, T-BATCH, T-SPEC and T-SRV have
gained since (T-BATCH ran the model three times then and runs it eight times now), T-TWO,
T-GGUF, T-AGAIN, T-LORA, and the ten checks added on 2026-12-24 (T-LIVE, T-ARGS, T-LIST,
T-DEQUANT, T-EXP, T-MATH, T-LINEAR, T-KFILE, T-TOKFILE and T-ISA; of these only T-ISA runs
the model), and those added on 2026-12-25 (T-PLACE, T-ABS, T-IO, T-MACHO, T-MACEMU without
the model, T-MACENV and T-MAKE; none runs the model) and on 2026-12-26 (T-STUB, T-KEEP,
T-Q8CONVERT and T-INSTALL, likewise). One later run has a time on record, 1 h 43 min while other work used the
machine ([D84](decisions.md#d84), 2026-12-16), before T-AGAIN, T-LORA and the checks
of 2026-12-24 and 2026-12-25 were part of the suite. On
2026-12-26 the checks that load the model took 57 minutes there beside other work, 31 of
them T-SPEC and 21 T-SRV ([D91](decisions.md#d91)); T-TOK, T-CHAT and `make check-nomodel`
had run before and are not in that time. The same day, with less beside it, 45 minutes: T-SPEC
26 and T-SRV 14 ([D92](decisions.md#d92)).

Run by hand, not part of `make check`:

| Test | What it proves |
|---|---|
| T-MACEMU with the model, T-MAC | The macOS build. T-MACEMU: its engine run on Linux with a stand-in for the macOS kernel (`make check-batch check-two Q=./q4asm-macemu`), against the oracles of those checks, and `gen` against the Linux build; T-SRV does not pass through it as it is written, on time limits of the test. T-MAC: the run on the MacBook itself against the outputs of the Linux build for the same commands (not done yet). See [machines/mbp2019.md](machines/mbp2019.md#what-is-verified) |
| T-LIST, T-DEQUANT, T-LINEAR on the model's files | The tensor table of both split files (`tests/list_ref.py`) and one tensor per weight format, bit for bit (`tests/dequant_check.py`), against gguf-py; `q4asm test-linear` on selected tensors of the model against a NumPy product on the weights as gguf-py reads them, which passed once with a checker that was not saved. No make target (`make check` runs the three on files the tests write) |
| T-PPL | Perplexity and agreement on a 2600-token text against llama.cpp with two batch sizes. No make target: `tests/nll_check.py` prints the figures from a logits dump of q4asm (2.6 GB) and the output of the reference tool, and has no pass or fail of its own |
| T-CTX | A conversation beyond 98,304 tokens, the limit before [D82](decisions.md#d82) (`make check-ctx`, `tests/ctx_check.py`, about 25 minutes): the project's documents, about 111,000 tokens, with a code word in the first lines and one behind position 98,304, both put there by the test; the answer names both; the server, ended and started again without drafts, takes the prompt from the file of kept conversations and gives the same answer; a prompt beyond 131,072 tokens is refused with status 400 |

## What the suite needs

- The two split files of the model: `MODEL`, their path without `-00001-of-00002.gguf`.
- For the reference data, a built llama.cpp tree that implements the `qwen4exp`
  architecture, and its `gguf-py`: `W`. `make build/ref` compiles `tests/ref.cpp` against
  it, and `make refs` writes the reference dumps once (it loads the model in llama.cpp,
  about two minutes).
- Both paths go on the command line (`make check MODEL=... W=...`) or into `local.mk`
  (copy `local.mk.example`). The `local.mk` of the development server is
  [`deploy/dl360p/local.mk`](../deploy/dl360p/local.mk).
- `make check-nomodel` needs neither of the two paths, only what follows.
- GNU binutils, which the build needs anyway: T-PLACE, T-ABS and T-MACHO read objects and
  programs with `nm`, `objdump` and `readelf`.
- `strace`, where it is installed, for the four cases of T-IO with interrupted writes;
  without it the check says so and runs the other 21.
- `llvm-objdump` (LLVM) for T-MACHO, and so for `make check` and `make check-nomodel`.
  `LLVM_OBJDUMP` names it where it has another name.
- Python 3 with NumPy (T-FWD*, T-LORA, T-ISA, T-HC, T-KEEP, T-Q8CONVERT, T-EXP, T-MATH, T-LINEAR, T-KFILE, T-DEQUANT) and gguf-py
  (T-LIST, T-DEQUANT, T-LINEAR, T-KFILE, and T-Q8CONVERT, which leaves its comparisons with
  it out where it is missing): that of the llama.cpp tree (`GGUF_PY`, by default
  `$(W)/gguf-py`) or an installed `gguf` package. T-CHAT installs jinja2 into a private
  environment under `build/`.
- T-SRV starts a server of its own on port 8197 (`PORT=` changes it). Only one q4asm
  should run at a time: two do not fit the memory of one socket.

## What is not covered

Kept current in the open items of [plan.md](plan.md). The ones a reader should know:
sampled (not greedy) generation with drafts is compared with plain generation only by
hand; the sampler itself has no test against llama.cpp's; some server cases judge what
the model answers, so another model file can fail them.

## Reviews

The first version of the forward pass and, later, the server, generation, threads,
tokenizer and kernels were each reviewed independently of their author; the findings and
what was done about each are listed in [plan.md](plan.md). The first performance review,
written when the engine still ran on one thread, is kept as a record in
[reviews/perf-review-2026-12-07.md](reviews/perf-review-2026-12-07.md).
