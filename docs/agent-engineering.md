# Project workflow guide

Scope: this repository, the q4asm program.
Purpose: find the current project authorities. This map grants no execution permissions.

## What q4asm is

An inference engine for one model, Qwen4-35B-A3B (GGUF, architecture `qwen4exp`), written
from scratch in x86-64 assembly: GNU as, Intel syntax, Linux, static, no libc. It is a
standalone command-line program. It was written for and measured on one server; since
[D87](decisions.md#d87) the same build finds the processor, the cores and the memory of
the machine it starts on and chooses its kernels, threads and the form of its weights
(`src/zenv.s`), and a second target builds it for macOS. It shares nothing with a llama.cpp installation on the same
machine, and work here must not stop, restart or reconfigure other services of that machine.
The rules and the layout of the development server are in
[machines/dl360p.md](machines/dl360p.md).

Goal, in order (decided 2026-12-07): first produce the same tokens as llama.cpp;
after that, reach the speed of llama.cpp on the same model and machine.

Status and next steps: [plan.md](plan.md).

## Sources

| Concern | Read when / scope | Authoritative source |
|---|---|---|
| Instructions | Every task | [CLAUDE.md](../CLAUDE.md) |
| Model mathematics (requirements for the forward pass) | Any work on layers, state, sampling | [SPEC.md](../SPEC.md); its section 14 lists what is uncertain |
| Milestones and open items | Planning; choosing the next task | [plan.md](plan.md) |
| Engineering rules R1-R6 | Any change under `src/` | [standards.md](standards.md) |
| Decisions | Before changing toolchain, kernel design, goals, version control | [decisions.md](decisions.md) |
| Code map | Finding a routine | [Code map](#code-map) below |
| Build | Building; cwd: the directory that holds the Makefile | [Makefile](../Makefile) |
| Commands, options, server routes | Running the program | [usage.md](usage.md) |
| Checks and test identities | Verifying a change | [Verification](#verification) below |
| Environment | Running anything | [Environment](#environment) below |
| Performance findings of the first version | History of the speed work (milestone M7) | [reviews/perf-review-2026-12-07.md](reviews/perf-review-2026-12-07.md) |
| Overviews for readers (no requirements, no numbers of their own) | Introducing the project; keep them in step when the sources above change | [README.md](../README.md), [architecture.md](architecture.md), [model.md](model.md), [hardware.md](hardware.md), [performance.md](performance.md), [testing.md](testing.md); figures: `tools/figures.py` writes `docs/img/` |
| The development server | Running or measuring there | [machines/dl360p.md](machines/dl360p.md) (hardware, system, paths, services, rules), [`deploy/dl360p/`](../deploy/dl360p/) |
| The macOS build | Any work on `src/macos.s`, `tools/elf2macho.py`, `tests/darwin_emu.s`, or code under `MACOS` | [machines/mbp2019.md](machines/mbp2019.md) |
| The laptop, and the GPU program | Running or measuring there; any work on `gpu/` | [machines/laptop.md](machines/laptop.md) |
| What the program finds on a machine and chooses | Any work on `src/zenv.s`, `src/kfile.inc`, or on a place in another file that calls into them | [hardware.md](hardware.md#running-it-on-another-machine), [D87](decisions.md#d87) |
| The AArch64 port | Any work under `a64/`; choosing its next milestone | [arm64.md](arm64.md) (the machine it was begun for, conventions, milestones A1 to A8, what is checked) |

## Code map

| File | Owns |
|---|---|
| `src/defs.inc` | Syntax mode, system call numbers, table layouts (`T_*`, `K_*`), ggml type ids (`GT_*`), limits (`MAX_CTX`), the section timer macros, the kernel view (`SEG_*`), the table of a request's tools (`TG_*`) and the state of the reader of tool calls (`TS_*`); with `MACOS`, the macro that makes every `syscall` a call of `os_call` |
| `src/main.s` | `_start`, the options ([usage.md](usage.md) lists them; `_start` reads them in any order, those of one letter from a table, `opt_tab`), command dispatch and the commands but `env`: `serve`, `gen`, `gen2`, `gen2s`, `fwd`, `fwd-route`, `tokenize`, `render`, `toolcall`, `list`, `dequant`, the test commands (`test-linear`, `test-linear-at`, `test-lookup`, `test-exp`, `test-math`) and the single-tensor benchmark `bench-mv`; loading the model files and the draft block of `-M` (`load_files`, `mtp_merge`), and from there the adapters (`lora_load` of `src/lora.s`) |
| `src/gguf.s` | Maps a GGUF file; fills the tensor table and the metadata table; stops on a file that is damaged (lengths, offsets and sizes past the end, types, a dimension of 0) |
| `src/dequant.s` | Dequantization to f32 for F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL |
| `src/fiber.s` | Two fibers for two requests at a time: the twin of the per-request statics (sections `fbss`, `fdata` of `chat.s`, `gen.s`, `http.s`), `fb_switch`, and `fwd_run`, which merges the passes of both |
| `src/thread.s` | Worker threads (raw `clone`, pinned), `pool_run` (every thread once), `pool_rows` (row jobs per NUMA node with stealing), `pool_pair` (short calls shared with two helper threads, [D24](decisions.md#d24)), what an idle thread prefetches ([D22](decisions.md#d22)) |
| `src/lora.s` | GGUF adapter validation, mapped float weights, low-rank activation projection, per-pair row deltas, embedding lookup and convolution materialization |
| `src/blas.s` | Products: `mv_begin` / `mv_act` / `mv_seg` / `mv_pair` / `mv_run`, `linear`, `dot_f32`, per-type timing |
| `src/qdot.s` | Activation quantization, the row job `mv_rows`, integer kernels (Q8_0 rearranged, Q4_K, Q5_K, Q6_K) and the f32 fallback kernel |
| `src/math.s`, `src/math2.s` | `expf`, `vexp8`, `sigmoidf`, `siluf`, `softplusf`, `sincos` |
| `src/vec.s` | RMS norm, element-wise silu / sigmoid / scale / swiglu, whole-tensor dequantization, half-precision rounding |
| `src/model.s` | Tensor lookup per block, weight placement (`model_localize`), workspaces and state sets, the batched forward pass (`fwd_batch`, `fwd_commit`), the indexer and sparse attention, the draft block and the draft head (`mtp_fill`, `mtp_draft`, `mtp_head_init`), dump records, the forced-expert test hook |
| `src/tok.s`, `src/unitab.inc` | Tokenizer: tables from the model file, pre-tokenizer, BPE; Unicode classes (generated data). Parts of it are in `src/ztok.s` |
| `src/gen.s` | Committed token sequence, `gen_feed`, checkpoints, kept sequences and their file (`park_switch`, `keep_write`, [D25](decisions.md#d25)), a step of generation with its drafts (`gen_next`: those of the draft block, the tokens the caller expects (`ext_ids`, the frame of a tool call), copies from the sequence and from the corpus of what was generated before; the rule of `-s gain` in the `gn_` routines, `gn_hook` among them), the sampler, the readers that hold an answer to a JSON object (`jc_step`) or to the grammar of tool calls (`tg_feed`) |
| `src/json.s` | JSON reading and writing |
| `src/chat.s` | Chat template, request parameters, prefix reuse, generation loop, tool calls, streaming |
| `src/http.s` | Socket, request reading, routes |
| `src/util.s`, `src/io.s` | Strings, numbers, lookup, memory, file mapping; buffered output, `die`, `exit_ok`. Every write to standard output ends in `out_write` of `src/zzio.s` |
| `src/zenv.s` | The entry point `env_start`: the processor's instructions, the cpus with their cores and memory nodes, the memory; from them the kernels, the default of `-t`, the cpu of every thread (`env_pin`), whether the expert stacks are copied and which form the weights get (`env_policy`), read-ahead of the chosen experts (`exp_ahead`); `q4asm env`. Linked last, as every `z*.s` file: no code before it moves |
| `src/zhparam.s` | `hp_check`, where `model_init` begins: the numbers the engine has as constants (widths, counts of heads, experts and blocks, which blocks have full attention, the constants of rope and of the PLE; 38 keys) against the metadata of the loaded file. The program stops at the first that differs. A key the file does not have is not checked. Its code lies in a section of its own, `zcode`, behind `.text` |
| `src/zpark.s` | The kept conversations: which one gives way (`park_keep`, `park_leave`), how many there are (`-c`, `n_park`) and their tables, the oldest of a file with too many passed over (`park_head`), no writing at the end when no request ran (`keep_stop`), `-q` in the id of the file (`lossy_id`), the large copy of `state_save` and `state_restore` on all threads (`set_copy`). Only the places below `n_park` and the spare one have memory: keep a conversation with `park_keep`, not with `park_save` of `gen.s`, which is there for the places of the code behind it |
| `src/zserve.s` | Requests that wait: the table of what is known of a request from its first start (`rq_*`), the head and the empty chunks of a stream while its prompt is read (`ka_check`, `ka_head`), the drop of a queued request whose client left (`sv_chat`), the wait for the other fiber's reading and the copy of its sequence (`sv_switch`). `chat.s` and `http.s` reach it through instructions of the same length. `RQ_N` in `defs.inc` must equal `PQ_N + 3` of `http.s`, which the assembler checks |
| `src/ztok.s` | What `src/tok.s` gained after its code had its place: the messages for an empty array of tokens or merges, the check that each of the 256 bytes is a token (`tok_ready`), the tables for a piece of more than 65,536 bytes (`tok_long`, `tok_short`) |
| `src/zzhook.s` | `hc_order` (called by `hc_mix`: the order of the activation that the kernel reads) and `pq_wait` (called by `feed_check`: is there a request that needs the long prompt to give way), in a file behind the kernels so that nothing measured moves |
| `src/zzio.s` | `out_write`, the write to standard output: a short write is continued, an interrupted one made again, any other failure ends the program with a message; the command `serve` goes on without the bytes (`out_serves`). `die_flush`, the flush of `die`. Linked last of all. The variables of a new `z*.s` file are taken out of the padding at its end (`.skip` in `zvars`), so that `.data` keeps its place in a page |
| `src/kfile.inc`, `src/zk_avx.s`, `src/zk_avx2.s`, `src/zk_vnni.s` | Kernels for the weights in the layout of the file: Q8_0 rows and K blocks with AVX2 and with AVX-VNNI, K blocks with AVX. One source, assembled three times; each object exports the table of its kernels |
| `src/macos.s` | Only with `MACOS`: `os_call`, the macOS system call for each Linux call of the engine; thread start and signal trampoline; the memory of the machine (`os_sysinfo`: `hw.memsize`). Its code is padded to a whole page ([Environment](#environment)) |
| `tools/elf2macho.py` | The linked ELF file as a static Mach-O executable |
| `tools/q8_convert.py` | Converts the BF16 matrices of a model file to Q8_0 (`plan`, `write`, `verify`): an overlay that is given to the engine before the model, or a whole file. The lists of names it converts are `MEASURED` and `OTHERS` in it |
| `deploy/install` | The installer of the service. It repeats from the engine the size of a state set, the header and identity of the file of `-k`, and the rule for copying weights, and from `tools/q8_convert.py` which BF16 matrices it converts. Change them together (T-INSTALL compares the first two with `src/`; the other two only with hand-worked cases) |
| `tools/`, the others | `draft_ids.py` writes a token list for `-F` from texts (`data/draft-ids.txt` is such a list); `ids_text.py` shows the token ids the server saves with `-L` as text, `replay.py` sends the saved requests again for timings; `keep_sim.py` plays them through the rules for kept conversations and prints how many tokens each reads; `membw.c`, a program in C, measures what the memory of a machine delivers to threads that only read ([D12](decisions.md#d12)); `figures.py` draws `docs/img/`; `snap.sh` packs the sources ([Work and collaboration](#work-and-collaboration)) |
| `tests/darwin_emu.s` | A stand-in for the macOS kernel on Linux (the build `q4asm-macemu`). It answers the question for the memory with 8 GiB, those of the MacBook |
| `gpu/q4g.c`, `gpu/q4g.cl` | A program of its own, not part of q4asm: the forward pass on an integrated GPU through OpenCL (`make q4g`). `gpu/first/` is the record of an earlier design that was slower; it is not built |
| `a64/` | The AArch64 port, as far as it goes ([arm64.md](arm64.md)): the files have the names of those of `src/` they follow; `a64/defs.inc` names the registers. Three files are the port's own: `thread.s` (a plainer pool with the entry points of `src/thread.s`), `qdotf.s` (the kernels for K rows in the form of the file, which `src/` has in `kfile.inc`) and `pooltest.s` (`test-pool`, T-POOL). `make q4asm-a64`, `make check-a64` |
| `tests/` | The scripts of the checks under [Verification](#verification): `<name>_check.py` is T-`<NAME>`, but `serve_check.py` (T-SRV; `serve_run.py` starts the server for it), `fwd_check.py` (T-FWD*; `fwd_route.py` writes llama.cpp's choice of experts for `fwd-route`), `nll_check.py` (T-PPL), and `dequant_check.py` and `list_ref.py`, which are T-DEQUANT and T-LIST on the model's files (`dequant_file_check.py` and `list_check.py` on written files). `place.txt` is the list that `place_check.py` (T-PLACE) compares with. The llama.cpp reference tool `ref.cpp`. `tests/data/req_tools.json`, a request with tools that T-SRV sends. `gen_unitab.py` holds only the sentence that it regenerates `src/unitab.inc`: the code that wrote that file is not in the repository. Three scripts time requests through a running server ([performance.md](performance.md#measuring)): `bench_requests.py`, `bench_long.py` and `bench_live.py`, whose `selftest` is T-LIVE |

Data flow: `gguf_load` -> `tok_init`, `model_init`, `model_localize` -> (`serve`: request ->
`chat_complete` -> prompt tokens -> `gen_feed` -> `fwd_batch` per batch -> `sample` -> text
to the client).

## Verification

Rule: [R5](standards.md#r5). Expected values come from an independent oracle, never from
q4asm itself.

| Test ID | Checks | Oracle | State |
|---|---|---|---|
| T-LIST | `q4asm list` over both split files; and over two files the test writes (every element type, metadata of every value type, a second alignment) | gguf-py tensor table (`tests/list_ref.py`; `tests/list_check.py` for the written files) | The model's files: passed by hand, no saved command. The written files: `make check-list`, and `make check-a64` for the AArch64 port |
| T-DEQUANT | One tensor per quantization type, bit for bit: of the model's files, and of a file the test writes (all eight element types, random blocks, any finite scale) | gguf-py `dequantize` (`tests/dequant_check.py`; `tests/dequant_file_check.py` for the written file) | The model's files: passed by hand. The written file: `make check-dequant`, and `make check-a64` for the AArch64 port |
| T-LINEAR | `q4asm test-linear` on selected tensors of the model; and on a file the test writes: matrices of the types that go through the float kernel (F32, F16, BF16, IQ4_NL), whole and in part, 1 to 4 threads, 1, 3 and 33 activations | NumPy product on gguf-py weights, within 1e-5 of the sum of the magnitudes (`tests/linear_check.py` for the written file; K tensors that go through the integer kernels of `src/kfile.inc` give the results of a quantized activation: T-KFILE checks them) | The model's tensors: passed once, checker not saved. The written file: `make check-linear`; `make check-a64` runs it for the AArch64 port too and asks for the bits of the x86 engine (on an AArch64 machine: for their recorded checksum) |
| T-EXP | `q4asm test-exp`: 18,001 values, each within 1.5e-7 of the exponential, relatively | NumPy `exp` in double precision, with the engine's two bounds on the argument (`tests/exp_check.py`) | `make check-exp`; `make check-a64` also asks the AArch64 port for the bits of the x86 engine |
| T-POOL | AArch64 port only: `q4asm-a64 test-pool` with 1 to 64 threads: 300 row jobs, 200 jobs of every thread, `pool_pair`, `part_range` | Every row exactly once, every thread exactly once a job, the shares in a row; and more than one thread at work (`a64/pooltest.s`, `tests/pool_check.py`) | `make check-a64` |
| T-MATH | `q4asm test-math` on 805 values between -30 and 30, 85 up to 1e-3 and 85 up to +-100: `sigmoidf`, `siluf`, `softplusf`, `sincos`, `vec_silu`, `vec_sigmoid`, `swiglu`, `vec_mul`, `vec_scale`, `rms_norm` without and with weights, `rms_norm4`, `f16_round` | NumPy in double precision, each within about twice the error found (`tests/math_check.py`) | `make check-math`; `make check-a64` also asks the AArch64 port for the bits of the x86 engine |
| T-FWD1 | One token: intermediate vectors of all 40 blocks and the logits | llama.cpp node dumps (`build/ref1`) | `make check-fwd` |
| T-FWD5 | Five tokens with the experts forced to llama.cpp's choice: the mapped vectors, state, logits | llama.cpp node dumps (`build/ref5`) | `make check-fwd` |
| T-FWD5F | Five tokens, free expert choice: argmax of the logits | llama.cpp logits (`build/ref5`) | `make check-fwd` |
| T-FWD5B | As T-FWD5, the five tokens in one batch | llama.cpp node dumps (`build/ref5`) | `make check-fwd` |
| T-TOK | Tokenizer on 34 texts (Turkish, code, white space, numbers, CJK, emoji, long pieces without a break, three of them beyond 65,536 bytes) | llama.cpp tokenizer (`build/ref ... tokens`) | `make check-tok` |
| T-TOKFILE | Tokenizer on a vocabulary the test writes (the 256 bytes, learned merges, whole words, contractions, runs of digits, keys that share a hash slot, in the table and not, characters of every class and length) and 86 texts, among them pieces of up to 131,000 bytes with merges over the 65,536th and bytes that are no UTF-8; the same vocabulary without the first byte, without `~` and without the last must be refused | A tokenizer in Python written from the pre-tokenizer's expression and the definition of BPE (`tests/tokfile_check.py`), for the 81 texts that are UTF-8; for the five that are not, and for all, the recorded checksum of the x86 engine's ids | `make check-tokfile` (x86 engine, with the checksum); `make check-a64` runs it for the AArch64 port beside the x86 engine (on an AArch64 machine: against the checksum alone) |
| T-Q8CONVERT | `tools/q8_convert.py` on a model the test writes, as one file and as two split files, with alignments of 32, 64 and 128: the converted blocks (exact halves, zeros, scales at the ends of half precision), everything else unchanged, the keys of the overlay; the engine's `list`, `dequant` and `test-linear` with the overlay before the model, behind it and with the whole file; the messages about metadata and the draft block of `-M` with an overlay; `verify` on files with one fault each; what `write` refuses, without leaving a file | A calculation of the rule in exact fractions, gguf-py's quantizer and reader, a GGUF reader in the test, NumPy for the products (`tests/q8convert_check.py`) | `make check-q8convert`; no model needed. Not covered: a run of the model with an overlay |
| T-CHAT | `q4asm render`: the prompt of 33 requests, some in three JSON spellings; `q4asm toolcall`: which of 67 parameter values become JSON | The chat template of the model file rendered by jinja2; hand-written expectations from llama.cpp's rule ([D11](decisions.md#d11)) | `make check-chat` |
| T-SPEC | Greedy generation with 1, 2, 3 and 4 drafts per round, with `-s auto` and with `-s gain` against none, seven prompts, one beyond 2051 tokens: tokens, logits of a later position, pooled keys; each prompt again with the draft head on the rows of `data/draft-ids.txt` (`-F`) and, where `MTP` is set, with the draft block of that file (`-M`) and with a table of `-s gain` put into copies of it | q4asm without drafts (which T-FWD* tie to llama.cpp) | `make check-spec` (`tests/spec_check.py`) |
| T-TWO | Two sequences in one pass, three pairs of prompts: `gen2` (the prompts and then the generation in passes for both sequences) and `gen2s` (a pass for each sequence in turn) print the same ids and the same checksums of both states | The ids of `-s 0 gen` for each prompt (`tests/two_check.py`) | `make check-two` |
| T-BATCH | The logits of 48 tokens run one at a time, 5 at a time, 16 at a time and all at once are the same bit for bit (kernels for several activations, state sets); so are those of 100 tokens run one at a time, as a batch of 64 and one of 36, and as one batch; and those of the 48 tokens run 16 at a time with the lookup tables copied (`-P`) | q4asm one token at a time (which T-FWD* tie to llama.cpp) | `make check-batch` |
| T-PPL | Perplexity of a 2600-token text and agreement on the most likely token | llama.cpp with batches of 8 and of 256 (`build/ref ... argmax`) | By hand: `tests/nll_check.py`, result in [plan.md](plan.md); not in `make check` (it writes a 2.6 GB dump) |
| T-SRV | The server over HTTP: routes, stream against non-stream, limits, seeds, UTF-8, tool calls, reasoning on request, cache and checkpoints, and about 45 malformed or hostile requests after which the server must still answer | The protocol and the answers expected from the model | `make check-srv` |
| T-AGAIN | A request asked again of a server with each of `-s 0`, `-s 3`, `-s auto` and `-s gain`: the same answer both times and as without drafts, and the second answer mostly accepted drafts (the copy from what was generated before); skipped without `MTP` | q4asm without drafts (which T-FWD* tie to llama.cpp) | `make check-again` |
| T-CTX | A conversation beyond 98,304 tokens, the limit before [D82](decisions.md#d82): one request with the project's documents, about 111,000 tokens, with a code word in the first lines and another behind position 98,304, and the question for both; the server, ended with SIGTERM and started again without drafts (`-s 0`), takes the prompt of the same request from the file of kept conversations; a prompt beyond the limit of the build gets status 400 from a server that goes on answering | The two code words the test wrote into the prompt; for the server started again, the answer of the first run (`tests/ctx_check.py`) | `make check-ctx` (about 25 minutes); not in `make check`. Result in [plan.md](plan.md) |
| T-ARGS | 225 checks: 137 lines that must end with the usage text (no command or an unknown one, an option without its value or a command, twice, or with a value it does not take, a command with a word too few), 33 that must end with a message of their own (a thread count of 0 or 49, a port of `serve` outside 1 to 65535, a ninth adapter, a model file that does not exist), 51 complete lines with the options in several orders, `env`, and three of the usage text itself | The usage text or the message and exit status 1, never a signal; for the complete lines exit status 0 and the size of the command's output; for the usage text the commands and options of [usage.md](usage.md), as two lists in the test (`tests/args_check.py`) | `make check-args` |
| T-GGUF | 148 model files: 43 for the reader, the tokenizer's tables and the tensor shapes (one valid, 42 with one fault each: lengths, counts, offsets and sizes past the end or wrapping, alignment, tensor types, a dimension of 0, data outside the file, tokenizer sizes, empty arrays of tokens or merges, a vocabulary without a byte, tensor shapes), 64 whose metadata states another number, type or length than the engine is built for, 41 whose metadata must pass: the message and exit status 1, never a signal | The fault each file was written with (`tests/gguf_check.py`) | `make check-gguf`; `make check-a64` runs the 41 files that are read with `list` and `tokenize` for the AArch64 port |
| T-KFILE | Products of Q4_K, Q5_K, Q6_K and Q8_0 rows read in the file's form (a matrix, one handed out in chunks, a stack of three), with 1 to 40 activations and 1, 2 and 4 threads, by the kernels of every level the processor has (`Q4ASM_ISA`, with `Q4ASM_MEM=file`: the stacks stay in the mapped file, the K matrices are copied as they are) and by the AArch64 port: the results, a batch against single products bit for bit, the same bits with every thread count, level and binary | NumPy on the weights as gguf-py dequantizes them, the activation quantized as `act_q8k` and `act_q8` define it (`tests/kfile_check.py`); the recorded checksum of the outputs | `make check-kfile`; `make check-a64` runs it for the port beside the x86 engine (on an AArch64 machine: against the checksum alone) |
| T-LORA | GGUF F16/F32/BF16 adapters, arbitrary ranks, stacked and scaled adapters, expert row ranges, embedding lookups, convolution weights, and invalid pairs against independent NumPy calculations | NumPy | `make check-lora`; `make check-a64` runs it for the AArch64 port and, on an x86-64 machine, beside the x86 engine, asking for the same bits |
| T-ISA | Every choice of kernels (`Q4ASM_ISA`: avx, avx2, vnni, as far as the processor goes) and of the form of the weights (`Q4ASM_MEM`: copy, file) gives the same products: a file with one matrix of each of Q8_0, Q4_K, Q5_K, Q6_K, four stacks of experts and a Q8_0 matrix whose rows are not whole blocks of 256; then the logits of 48 tokens of the model with the kernels of each level and the experts in the file | NumPy on the blocks decoded as the GGML formats define them, with the activation quantized as the engine does; among the choices and against the machine's own, the same bytes (a stack of Q8_0 experts: among the choices with the same copy) | `make check-isa` (`tests/isa_check.py`); `make check-isa-file` runs the part on the written file alone, without the model |
| T-HC | The hyper-connection mix (`hc_mix`), which normalizes and quantizes in one pass and does not go through `mv_act`: the down product, the inject values and the mixed stream, for one token and three, with every level of kernels the processor has; the same bytes among the levels | NumPy, within 1e-3 of the largest value; `make check-hc` (`tests/hc_check.py`, which links the objects of the engine with `tests/hc_driver.s`); needs no model |
| T-STUB | Requests that wait at the server, with a stub model | Answers formed in Python (`tests/serve_stub_check.py`, which links the objects of the engine with `tests/serve_stub.s`) | `make check-serve-stub`; needs no model |
| T-KEEP | The kept conversations and their file: `park_switch`, `gen_park`, `keep_write`, `keep_read`, `keep_stop`, `lossy_id`, `state_save` and `state_restore`, called from a program linked with the engine's objects and stand-ins for the model | The rules and the format written again in Python (`tests/keep_check.py`, `tests/keep_driver.s`) | `make check-keep` |
| T-LIVE | `tests/bench_live.py`, the benchmark of requests that arrive while others run, against itself: its arithmetic, its request path against a stand-in for the server, its file of rows and its table | Values worked out by hand (percentiles, the interval of a mean, the figures of a run, the lines of the table from rows written by hand); for the arrivals, the same for a seed and exponential gaps at the rate; what the stand-in was written to send | `make check-live` (the script's `selftest`; no model) |
| T-PLACE | The code of the Linux build lies where it is recorded, for the 18 files that are not `z*.s` and not `src/main.s` and the three `zk_*.s` with the kernels for AVX2 and AVX-VNNI: the address of every code symbol (467), where the code of each file begins and how long it is, and in `src/blas.s`, `qdot.s`, `model.s`, `thread.s`, `gen.s`, `math.s`, `math2.s`, `vec.s`, `dequant.s` and the `zk_*.s` where the instructions that are not padding begin inside each symbol (299 symbols; of the 16 that hold data, the bytes); and the constants and variables have the sizes, file by file, and the places within a page that are recorded. Not seen: data that moves inside one file; the code of `src/main.s` and of the other `z*.s` files; code that moves between two symbols of a file outside those twelve | The recorded list `tests/place.txt`, of the build of [D91](decisions.md#d91) linked under `LC_ALL=en_US.UTF-8`, binutils 2.47 (the build of 2.46 on the server passes too) (`tests/place_check.py`). A program linked in the order of the C locale passes when only `src/math.s` and `src/math2.s`, and `src/zk_avx.s` and `src/zk_avx2.s`, have changed places | `make check-place`; how the list is renewed is under [Environment](#environment) |
| T-ABS | No instruction of any object of the build has a constant for the address of a memory operand: the name of a constant of another file, or of one defined behind the line, used without `offset` ([Environment](#environment)) | The objects themselves (`nm`, `objdump -dr`): an address that carries no relocation, or one relocated to a constant. The check first assembles six forms of the mistake and nine lines that are none and must tell them apart (`tests/abs_check.py`) | `make check-abs`, on the objects of the Linux build and of the two macOS builds |
| T-IO | Standard output arrives whole, or the run ends with a message and exit status 1: `test-exp` and `list` over four written files, to a pipe, to `/dev/full`, to a pipe whose reader is gone, to a pipe of one page with the program stopped and continued inside its write, and, where `strace` is installed, with writes that fail with EINTR; 25 cases, 21 without `strace`. To a pipe whose reader is gone it is started with SIGPIPE ignored: otherwise the signal ends it. No case for `serve`, which goes on without the bytes | The listing formed from what the test wrote; for `test-exp` the bytes of the plain run (`tests/io_check.py`) | `make check-io`; `make check-a64` for the AArch64 port |
| T-MACEMU | The macOS build's engine (`MACOS`) with `tests/darwin_emu.s` in the place of the kernel: the checks of this table that this machine can run, and the tokens and state checksum of `gen` | The same checks' oracles; for `gen`, the Linux build | Without the model, in `make check`: `make check-macemu` (T-ARGS, T-GGUF, T-LIST, T-DEQUANT, T-EXP, T-MATH, T-LINEAR, T-LORA, T-KFILE, T-TOKFILE, T-Q8CONVERT, T-ISA on the written file, T-IO). With the model, by hand: `make check-batch check-two Q=./q4asm-macemu`; T-SRV does not pass through it as it is written. State in [machines/mbp2019.md](machines/mbp2019.md) |
| T-MACHO | `q4asm-macos` is a Mach-O file the 10.14.6 kernel's loader rules accept: no header flag but NOUNDEFS, page zero, one readable and executable segment at the start of the file, page-aligned segments, the entry point in an executable segment, no dynamic linker; and it holds the segments of `build/mac/q4asm.elf` with their bytes | `llvm-objdump --macho --private-headers` and the rules in `mach_loader.c`; `nm` and `readelf -lW` of the ELF file (`tests/macho_check.py`) | `make check-macho`; it fails where `llvm-objdump` is not installed. State in [machines/mbp2019.md](machines/mbp2019.md) |
| T-MACENV | The `memory:` line of `q4asm env`: the Linux build prints the memory of the machine, the macOS build what the system answers it | The C library's `sysconf`; for `q4asm-macemu` the 8192 MiB that `tests/darwin_emu.s` answers (`tests/macenv_check.py`) | `make check-macenv` |
| T-INSTALL | `deploy/install`: choices, refusals that change nothing, installing, the way back after a server that fails, the units whole after an interruption; the real program takes the options that are chosen | Values worked out by hand; stand-ins for systemctl (start limit, `daemon-reload`), loginctl, journalctl and the engine; no systemd (`tests/install_check.py`) | `make check-install`, about 40 s, four parts at a time |
| T-MAKE | The check targets of the Makefile against themselves: all phony; every one in `make check` but `check-ctx` and `check-a64`; `check` begins with `check-nomodel`, `need-model`, `need-refs`, `build/ref`; no check ignores a failure, runs nothing or runs `$(Q)` without depending on it; every `tests/*_check.py` is run by a target or named as left out; `check-nomodel` holds every check that needs neither the model nor the llama.cpp tree, and no other; those that are given the program run through `q4asm-macemu` too, but for T-HC, T-STUB, T-KEEP, T-MACENV, T-INSTALL and T-MAKE; `check-fwd` stops when a dump is missing; the recorded checksums of T-EXP, T-MATH and T-LINEAR are what the engine writes | make's own reading of the Makefile (`make -n`, `make -p`), a stand-in for the program, the checksums in the Makefile (`tests/make_check.py`) | `make check-make` |
| T-MAC | The program on the MacBook itself | The outputs of the Linux build for the same commands | Not run yet: steps in [machines/mbp2019.md](machines/mbp2019.md) |

Test IDs are stable: keep an ID when a test moves or is renamed, retire it explicitly, never
reuse it. They are separate from rule IDs (R*) and milestone IDs (M*).

`make check` runs `make check-nomodel` first, the checks that need neither the model nor
a llama.cpp tree: T-PLACE, T-LIVE, T-ARGS, T-GGUF, T-LIST, T-DEQUANT and T-LINEAR on
written files, T-EXP, T-MATH, T-LORA, T-KFILE, T-TOKFILE, T-Q8CONVERT, the part of T-ISA on the
written file, T-HC, T-STUB, T-KEEP, T-IO, T-ABS, T-MACHO, T-MACEMU for the checks without the model, T-MACENV,
T-INSTALL and T-MAKE. Then `need-model` and `need-refs` stop it when `MODEL` is not set or a dump of
`make refs` is missing. Then it runs T-ISA, T-TOK, T-CHAT, T-FWD*, T-BATCH, T-TWO, T-SPEC,
T-SRV and T-AGAIN. It fails on any mismatch (T-SRV
starts a server of its own on port 8197, `PORT=` changes it). No time of a whole run on a
quiet machine is on record for the suite as it is: the 25 minutes that stood here were
written on 2026-12-08, when `make check` ran T-TOK, T-CHAT, T-FWD*, T-BATCH, T-SPEC and
T-SRV only, and the one run with a time on record took 1 h 43 min beside other sessions'
work ([D84](decisions.md#d84), 2026-12-16). T-LIST,
T-DEQUANT and T-LINEAR on the model's own files are not in it; see [plan.md](plan.md). Neither is T-CTX
(`make check-ctx`, a conversation beyond 98,304 tokens, about 25 minutes): run it when
the context limit or anything sized by it changes.

Reference data: `tests/ref.cpp` built against the libraries of a llama.cpp tree that
implements the architecture (`make build/ref`, the tree is `W` of the Makefile) produces token ids, logits and every named intermediate tensor for a token list;
`make refs` writes `build/ref1` and `build/ref5` (it loads the model in llama.cpp, about
two minutes). `make check-fwd` runs T-FWD1, T-FWD5, T-FWD5B and T-FWD5F against them and stops with a message that names `make refs` when one of the two is missing. The other
reference tests take the location of gguf-py from `GGUF_PY` (the Makefile sets it to
`$(W)/gguf-py`).

Limit stated by the specification: bit-exact logits against llama.cpp are not reachable from
the mathematics alone (SPEC.md section 14, point 1). The acceptance criterion for the
forward pass is in [plan.md](plan.md).

## Environment

- Toolchain: GNU binutils (`as`, `ld`) on Linux x86-64. Processor level: AVX and F16C only
  ([R2](standards.md#r2)), but for the kernels that `src/zk_avx2.s` and `src/zk_vnni.s`
  assemble from `src/kfile.inc`, which run only where the processor reports AVX2 or
  AVX-VNNI. (`src/zk_avx.s` assembles its K kernels within the rule, for an AVX machine
  whose experts stay in the file.) The checks also need `llvm-objdump` (LLVM), for
  T-MACHO.
- Constants of another file: in Intel syntax GNU as takes a name it does not know yet for
  an address. A constant (`.equ`) of another file, or of the same file but defined
  further down, that stands alone as an operand becomes a load from that address, not
  the number. Write `offset NAME`. T-ABS finds the mistake in the objects; it does so
  more surely when data that lies in `.text` has a named label behind it.
- Code placement: the kernels of `src/qdot.s` and the code around them were measured where
  they lay, to the byte, last at `74a29ad` ([D86](decisions.md#d86)). The commit after it,
  `d279755`, moved them without a measurement on record ([D89](decisions.md#d89)); what is
  kept from there to D90 is the layout of `d279755`, and since D89 to whole pages behind
  `src/main.s`. Since [D91](decisions.md#d91) it is the layout of the build the service ran
  from 2026-12-21 to 2026-12-26, whose kernels are others. A change for another machine goes into a `z*.s` file (linked
  last) and reaches the other files through instructions that replace instructions of the
  same length; `nm` of the build before and after shows that no symbol of `.text` moved,
  and that data moved by whole pages only. Where a file itself has to grow (the test
  commands of `src/main.s`, [D89](decisions.md#d89)), the `.skip` at the end of its code
  and of its constants makes the growth a whole page each: `nm` then shows that what lies
  before the file did not move, that what lies behind it moved by whole pages, and that
  only symbols of the file itself moved otherwise. Compare builds made under the same locale: the
  files are linked in the order `$(wildcard)` gives, which is the locale's (`math2.o`
  before `math.o` under `en_US.UTF-8`, after it under `C`), and the other order moves the
  code of `math.s`, `math2.s`, `zk_avx.s` and `zk_avx2.s`, and 110 constants by 16 bytes.
- T-PLACE (`make check-place`, since [D90](decisions.md#d90)) makes the comparison of the
  code against `tests/place.txt`; `src/main.s` has its sizes in the Makefile
  (`MAIN_SIZES`, and `MAIN_SIZES_MAC` for the macOS builds, where a system call is 5 bytes
  and not 2). Of the constants and variables it compares the sizes, file by file, and the
  places within a page. The check also
  fails on changes the rule allows: a symbol that moves inside its file's own padding, a
  new label, an instruction of one of the files with kernels that begins elsewhere. Then renew
  the list, `python3 tests/place_check.py --write q4asm tests/place.txt`, on a build
  linked under `LC_ALL=en_US.UTF-8` (another order is refused). It prints what changed
  against the old list, and the commit says why.
- The name of a new `z*.s` file matters: it must sort behind `zk_vnni.s`, or the file is
  linked before the kernels of `src/kfile.inc` and moves them. That is why `src/zzio.s`
  has its name: linked in the place of a `zio.s` it moves the 48 code symbols of the
  three `zk_*.s` files by 192 bytes (tried 2026-12-25). `src/zhparam.s` sorts before
  them and has its code in the section `zcode`, which the linker puts behind `.text`.
  Code behind the kernels can still move data: when it passes the end of a page, the
  constants and variables of every file move by a page, as they did with D90.
- `src/macos.s` lies in the middle of the link and has code in the two macOS builds only.
  That code ends with `.org os_end0 + 4096`, a whole page behind where it ended before
  D90. New code of the layer goes between `os_end0` and that line. The code above
  `os_end0` must keep its size; nothing reports it when it does not.
- The macOS program is built on Linux with the same tools and Python 3
  (`make q4asm-macos`); nothing is built on the MacBook.
- The AArch64 port needs the cross binutils and `qemu-aarch64-static` on an x86-64
  machine ([arm64.md](arm64.md)).
- The model is two GGUF split files outside this directory; their location is passed on the
  command line (`MODEL` of the Makefile for the checks, set in `local.mk`).
- Measurements need a quiet machine: other programs compete for processors and memory
  bandwidth, and only alternating runs of two builds compare. One q4asm at a time. Do not
  drop the page cache of a machine that others use.
- `build/` holds objects, the reference tool and reference dumps; it is generated and can be
  rebuilt, but the dumps take a model load each.

## Work and collaboration

- Requirements owner: SPEC.md for mathematics, plan.md for milestones. No hosted tracker.
- Version control: this directory is its own git repository, `build/` excluded
  ([D4](decisions.md#d4)), branch `main`, published on GitHub since 2026-12-08
  ([D23](decisions.md#d23)). Commit every step that passes `make check` (decided 2026-12-08) and push it without asking (decided the same day); no pull requests. One branch, `main`: the branches of the machines were merged into it on 2026-12-24 ([D87](decisions.md#d87)). Commit trailers and documents
  name the tool as "Claude Code" only.
- Before an edit made by a script, run `tools/snap.sh <label>`: it packs the sources into
  `snapshots/`, so that work since the last commit survives a script that goes wrong.

## Workflow routing

Default for matching development tasks (chosen 2026-12-07):

| Requested outcome | Skill |
|---|---|
| Project setup or refresh | `agent-engineering:setup-project` |
| Plan only | `agent-engineering:plan-change` |
| Full implementation workflow | `agent-engineering:deliver-change` |
| Implement an accepted slice only | `agent-engineering:implement-change` |
| Verify only | `agent-engineering:verify-change` |
| Analyze a change | `agent-engineering:review-change` |
| Correct review findings | `agent-engineering:remediate-findings` |
| Authorized commit | `agent-engineering:publish-change` (commit and push of a step that passed `make check`; no pull requests) |

Skill selection authorizes nothing by itself: no commit, no test run during review, no
production change.

## Adoption record

Approach: Adopt our recommended baseline (selected 2026-12-07).
Workflow selection: Default for matching tasks (selected 2026-12-07).

| Practice | Disposition | Source or decision | Scope and rationale |
|---|---|---|---|
| Engineering rules R1-R6 | Accepted | [standards.md](standards.md) | All of `src/`; all six accepted |
| Independent-oracle verification | Established | Shared workflow contract; [R5](standards.md#r5) | Every kernel and layer |
| Stable test IDs (T-*) | Accepted | This guide, Verification | All checks; accepted with `make check` |
| `make check` as the single check command | Accepted | This guide, Verification | Requirement accepted; the target `check` is in the [Makefile](../Makefile) since 2026-12-08 |
| Requirements owners (SPEC.md, plan.md) | Accepted | Answer at setup | Mathematics and milestones |
| Decision record | Accepted | [decisions.md](decisions.md) | Significant trade-offs only |
| Own git repository | Accepted | [D4](decisions.md#d4), [D23](decisions.md#d23) | Created 2026-12-07; on GitHub since 2026-12-08 |
| Goal order: correctness, then llama.cpp speed | Accepted | [D3](decisions.md#d3) | Whole program |
| Default workflow routing | Accepted | This guide, Workflow routing | Development tasks in this directory |
| In-program timer and benchmark command | Accepted | perf-review PERF-004; [performance.md](performance.md#measuring) | Speed work only; both are in the program: the section timers that `gen`, `fwd` and `bench-mv` print, and the command `bench-mv` |

Documentation coverage: every baseline topic has a source above. Gap: no glossary (terms
are defined in SPEC.md where used). The two other gaps of the setup are closed: the build
line of the reference tool is the rule `build/ref` of the Makefile, and the check catalog
is the table under [Verification](#verification).
