# Testing

How it is known that 27,000 lines of assembly compute the same model as llama.cpp. This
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
make check
```

| Test | What it proves | Against |
|---|---|---|
| T-ARGS | 55 command lines: those that name no command or stop where a value should follow (every option alone, the options without a value as the last word) must end with the usage text and exit status 1, never a signal; complete ones, every option directly before the command among them, must run it | the usage text; exit status 0 and the size of the command's output for the complete lines |
| T-GGUF | 29 model files with one fault each: lengths, counts and offsets past the end of the file or wrapping, `general.alignment`, tensor types the engine does not read, data that is not whole blocks or not aligned or past the end, too many tokens or merges, strings past the byte pool, tensors of another shape; each must stop the program with its message and exit status 1, never a signal (one file is sparse, 11.5 GB on paper) | the fault each file was written with |
| T-ISA | The kernels and the form of the weights are chosen when the program starts ([hardware.md](hardware.md#running-it-on-another-machine)); every choice the processor can run gives the same products. A file with one matrix of every integer type (Q8_0, Q4_K, Q5_K, Q6_K), four stacks of experts and a Q8_0 matrix whose rows are not whole blocks of 256, multiplied with each of AVX, AVX2 and AVX-VNNI kernels, with the weights copied and with the experts left in the file: within 2e-4 of the expected products, and the same bytes among the choices (the stack of Q8_0 experts among the choices with the same copy: [usage.md](usage.md#the-machine)). Then the logits of 48 tokens of the model with the kernels of each level and the experts in the file: the same bytes as with the machine's own choice. Not covered: the model with a private copy of every matrix, on a machine that does not choose it itself | NumPy: the blocks decoded as the GGML formats define them, the activation quantized as the engine quantizes it; q4asm with its own choice (which the tests below tie to llama.cpp) |
| T-LIST (written files) | The tensor table of two files the test writes: every element type a file may hold, one to four dimensions, metadata of every value type with arrays, a second file with another alignment (`make check-list`; `make check-a64` runs it and the `list` files of T-GGUF on the AArch64 port) | the table gguf-py reads |
| T-DEQUANT (written file) | A file the test writes with a tensor of each of the eight element types, random blocks, any finite scale: the values of `q4asm dequant`, bit for bit, and the count rounded down to whole blocks (`make check-dequant`) | gguf-py's dequantizer |
| T-EXP | The 18,001 values of `q4asm test-exp`, each within 1.5e-7 of the exponential (`make check-exp`); the AArch64 port must write the bits of the x86 engine (`make check-a64`) | NumPy's `exp` in double precision |
| T-MATH | The functions built on the exponential and the vector helpers of the forward pass (`q4asm test-math`: sigmoid, SiLU, softplus, sine and cosine, the vector forms, the RMS norm, rounding to half precision) on three files of values (between -30 and 30, tiny ones, ones beyond the bounds of the exponential), `make check-math`; the AArch64 port must write the bits of the x86 engine | NumPy in double precision |
| T-LINEAR (written file) | The product of a matrix with a vector, `q4asm test-linear`, for matrices a test writes of the types that go through the float kernel (F32, F16, BF16, IQ4_NL): whole and in part, 1 to 4 threads, one activation and batches of 3 and 33, which must equal single products bit for bit (`make check-linear`); for the AArch64 port also the bits of the x86 engine, on an AArch64 machine their recorded checksum (`make check-a64`) | NumPy on the weights as gguf-py dequantizes them |
| T-POOL (not in `make check`: `make check-a64`) | The thread pool of the AArch64 port, which is not a translation of `src/thread.s`: `q4asm-a64 test-pool` with 1 to 64 threads | every row of 300 row jobs computed exactly once, every thread once in each of 200 jobs, and the work shared among the threads |
| T-KFILE | Products of Q4_K, Q5_K, Q6_K and Q8_0 rows read in the file's form, for a matrix, a matrix handed out in chunks and a stack of three, with 1 to 40 activations and 1, 2 and 4 threads. The x86 engine is run with the weights in the file's form (`Q4ASM_MEM=file`: the stacks stay in the mapped file, the K matrices are copied as they are) and the kernels of every level its processor has (AVX, AVX2, AVX-VNNI: `src/kfile.inc`), and for the Q8_0 rows also as it is; the AArch64 port as it is. A batch gives every activation the bits a single product gives it, and a product has the same bits with every thread count, every level and in both builds; the outputs have a recorded checksum (`make check-kfile`, `make check-a64`). Where the x86 engine places Q8_0 rows it sums them in another order: those products are compared with the oracle, with single products and among the levels | NumPy on the weights as gguf-py dequantizes them, with the activation quantized as the kernels define it |
| T-LORA | GGUF adapters (F16, F32, BF16; any rank; stacked and scaled; expert row ranges, embedding lookups, convolution weights; batches of 2 to 40 activations as single products; invalid pairs refused), `make check-lora`; `make check-a64` runs it for the AArch64 port and asks for the bits of the x86 engine | independent NumPy calculations |
| T-TOK | The tokenizer on 32 texts: Turkish, code, white space, numbers, CJK, emoji, long pieces without a break | llama.cpp's tokenizer |
| T-TOKFILE | The tokenizer on a vocabulary the test writes and 81 texts, without the model: bytes, learned merges, whole words, contractions, runs of digits, keys that share a hash slot (two that are both in the table, in each way two entries can differ, and one that is not there beside one that is), characters of every class and length, also at the end of the text, pieces longer than the merge table, bytes that are no UTF-8; both builds (`make check-tokfile` for the x86 engine, `make check-a64` for both) | A tokenizer in Python written from the pre-tokenizer's expression and the definition of BPE, for the 76 texts that are UTF-8; for the five that are not, and for all, the recorded checksum of the x86 engine's ids, and in `make check-a64` on an x86-64 machine that engine beside the port |
| T-CHAT | The prompt that 33 chat requests become, among them every way a request names a reasoning effort ([D83](decisions.md#d83)); which of 60 tool-call parameter values are sent as JSON | the model file's own template rendered by jinja2; llama.cpp's parsing rule |
| T-FWD1 | One token: the intermediate vectors of all 40 blocks and the logits | llama.cpp node dumps |
| T-FWD5 | Five tokens with state, the experts forced to llama.cpp's choice | llama.cpp node dumps |
| T-FWD5B | The same five tokens as one batch | llama.cpp node dumps |
| T-FWD5F | Five tokens, free choice of experts: the most likely token | llama.cpp logits |
| T-BATCH | 48 tokens one at a time, 5 at a time, 16 at a time and all at once, and 100 tokens one at a time, in a full batch of 64 and one of 36, and in one batch, and 16 at a time with the lookup tables copied (`-P`): identical logits, compared byte by byte | q4asm one token at a time |
| T-TWO | Two sequences in one pass (`gen2`): the prompts and then the generation of two texts in passes for both, against a pass for each in turn (`gen2s`) and against `gen` for each text: the same ids and the same checksums of both states, three pairs of texts | the batch layout of [D34](decisions.md#d34) |
| T-SPEC | Greedy generation with 1, 2, 3 and 4 drafts per round, with `-s auto` and with `-s gain` against none, seven prompts, one beyond 2051 tokens: tokens, later logits, attention keys; with `MTP` set (`local.mk`), each prompt also with the draft block of that file (`-M`) and 3 drafts a round; and each prompt with the draft head on the rows of `data/draft-ids.txt` (`-F`) with `-s 3`, `-s 4`, `-s auto` ([D81](decisions.md#d81)) and `-s gain` ([D84](decisions.md#d84)). `gen` gives its prompt to `mtp_follow` as the server does ([D57](decisions.md#d57)), so the last prompt's drafts come from a head that has taken up rows. With `MTP` set, each prompt also runs `-s gain` with a copy of that file that carries a table of 52 zeros (the key `q4asm.gain.cal`, [D85](decisions.md#d85)): the engine says that the file brings the table, the tokens are those of plain decoding, and over the prompts fewer drafts are made than with the table in use otherwise; a copy with 51 numbers and one with 52 integers are left aside (one prompt each; with a file that has no table of its own, the drafts must be those of the engine's table and not those of the zeros) | q4asm without drafts |
| T-SRV | The server: routes, streaming against non-streaming, limits, seeds, UTF-8 (also an answer in which the model breaks a character), tool calls, reasoning on request (beside the content, streamed before it, cut by `max_tokens`, sent back in the next turn, before a tool call), `tool_choice`, stop strings, `response_format`, tool calls under the grammar of the tool list (unknown function, waived parameter, `parallel_tool_calls`), the prompt cache and its checkpoints (a new conversation that shares the system prompt of a long one, and a third that goes back to the pinned checkpoint where the second parted; a request that goes back four turns; a request whose end changes twice), two conversations in turn (the one that was left comes back from where it was and answers as if it had not been left), a second connection during a long prompt (health answers, a short request goes first), two and three requests at a time (the texts they give alone), a kill after the idle server wrote its file (`-K`) and a restart (SIGTERM, start again: the conversation comes back from the file of `-k` with the same answer), the requests saved by `-L` (the document as it was sent, the token ids of its prompt), seven sampled requests with and without tools whose answers must be the same from a server started with `-G` (the sampler without its short cuts, [D63](decisions.md#d63)), and about 45 malformed or hostile requests after which it must still answer | the protocol; every request also passes its prompt to `mtp_follow` ([D57](decisions.md#d57)) |
| T-AGAIN | A request asked again, of a server with each of `-s 0`, `-s 3`, `-s auto` and `-s gain`: two requests twice at temperature 0, the two answers the same and those of `-s 0`, and with the draft options at least half of the 120 tokens of the second answer accepted drafts (the copy from what the server generated before, which `gen` cannot reach); skipped without `MTP` | q4asm without drafts (which T-FWD* tie to llama.cpp) | `make check-again` |
| T-LIVE | The benchmark of requests that arrive while others run (`tests/bench_live.py`, [D88](decisions.md#d88)) measures what it says: `make check-live` runs its `selftest`, which needs no model: the arrivals (the same for a seed, exponential gaps at the rate), percentiles and the interval of a mean on known values, the share of the two kinds of request for every seed, the lines of a stream, four requests against a stand-in for the server (a good stream, a refusal, a line that is not the format, a stream without usage) each sent at its moment, the key of a run and which rows count, the options that are refused, the table from rows written by hand, and a file with lines cut off. With each of 24 errors put into the file it fails |

The run takes about 30 minutes, most of it T-SPEC and T-SRV, which generate text.

Run by hand, not part of `make check`:

| Test | What it proves |
|---|---|
| T-MACEMU, T-MACHO, T-MAC | The macOS build: run on Linux with a stand-in for the macOS kernel (`make check-batch check-two check-srv Q=./q4asm-macemu`), the form of the Mach-O file, and the run on the MacBook itself (not done yet), see [machines/mbp2019.md](machines/mbp2019.md#what-is-verified) |
| T-LIST, T-DEQUANT on the model's files | The tensor table and one tensor per weight format, bit for bit, against gguf-py (`make check` runs both on files the tests write) |
| T-PPL | Perplexity and agreement on a 2600-token text against llama.cpp with two batch sizes (`tests/nll_check.py`; it writes a 2.6 GB dump) |
| T-CTX | A conversation beyond 98,304 tokens, the limit before [D82](decisions.md#d82) (`make check-ctx`, `tests/ctx_check.py`, about 25 minutes): the project's documents, about 111,000 tokens, with a code word in the first lines and one behind position 98,304; the answer names both; the server, ended and started again without drafts, takes the prompt from the file of kept conversations and gives the same answer; a prompt beyond 131,072 tokens is refused with status 400 |

## What the suite needs

- The two split files of the model: `MODEL`, their path without `-00001-of-00002.gguf`.
- For the reference data, a built llama.cpp tree that implements the `qwen4exp`
  architecture, and its `gguf-py`: `W`. `make build/ref` compiles `tests/ref.cpp` against
  it, and `make refs` writes the reference dumps once (it loads the model in llama.cpp,
  about two minutes).
- Both paths go on the command line (`make check MODEL=... W=...`) or into `local.mk`
  (copy `local.mk.example`). The `local.mk` of the development server is
  [`deploy/dl360p/local.mk`](../deploy/dl360p/local.mk).
- Python 3 with NumPy (T-FWD*, T-LORA, T-ISA, T-EXP, T-MATH, T-LINEAR, T-KFILE, T-DEQUANT) and gguf-py
  (T-LIST, T-DEQUANT, T-LINEAR, T-KFILE): that of the llama.cpp tree (`GGUF_PY`, by default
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
