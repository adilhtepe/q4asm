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
| `src/defs.inc` | Syntax mode, system call numbers, table layouts (`T_*`, `K_*`), ggml type ids (`GT_*`), limits (`MAX_CTX`), the section timer macros, the kernel view (`SEG_*`) |
| `src/main.s` | `_start`, options (`-t` threads, `-b` batch), command dispatch, the single-tensor benchmark `bench-mv` |
| `src/gguf.s` | Maps a GGUF file; fills the tensor table and the metadata table |
| `src/dequant.s` | Dequantization to f32 for F32, F16, BF16, Q8_0, Q4_K, Q5_K, Q6_K, IQ4_NL |
| `src/fiber.s` | Two fibers for two requests at a time: the twin of the per-request statics (sections `fbss`, `fdata` of `chat.s`, `gen.s`, `http.s`), `fb_switch`, and `fwd_run`, which merges the passes of both |
| `src/thread.s` | Worker threads (raw `clone`, pinned), `pool_run` (every thread once), `pool_rows` (row jobs per NUMA node with stealing), `pool_pair` (short calls shared with two helper threads, [D24](decisions.md#d24)), what an idle thread prefetches ([D22](decisions.md#d22)) |
| `src/lora.s` | GGUF adapter validation, mapped float weights, low-rank activation projection, per-pair row deltas, embedding lookup and convolution materialization |
| `src/blas.s` | Products: `mv_begin` / `mv_act` / `mv_seg` / `mv_pair` / `mv_run`, `linear`, `dot_f32`, per-type timing |
| `src/qdot.s` | Activation quantization, the row job `mv_rows`, integer kernels (Q8_0 rearranged, Q4_K, Q5_K, Q6_K) and the f32 fallback kernel |
| `src/math.s`, `src/math2.s` | `expf`, `vexp8`, `sigmoidf`, `siluf`, `softplusf`, `sincos` |
| `src/vec.s` | RMS norm, element-wise silu / sigmoid / scale / swiglu, whole-tensor dequantization, half-precision rounding |
| `src/model.s` | Tensor lookup per block, weight placement (`model_localize`), workspaces and state sets, the batched forward pass (`fwd_batch`, `fwd_commit`), the indexer and sparse attention, dump records, the forced-expert test hook |
| `src/tok.s`, `src/unitab.inc` | Tokenizer: tables from the model file, pre-tokenizer, BPE; Unicode classes (generated data) |
| `src/gen.s` | Committed token sequence, `gen_feed`, checkpoints, kept sequences and their file (`park_switch`, `keep_write`, [D25](decisions.md#d25)), the sampler |
| `src/json.s` | JSON reading and writing |
| `src/chat.s` | Chat template, request parameters, prefix reuse, generation loop, tool calls, streaming |
| `src/http.s` | Socket, request reading, routes |
| `src/util.s`, `src/io.s` | Strings, numbers, lookup, memory, file mapping; buffered output, `die`, `exit_ok` |
| `src/zenv.s` | The entry point `env_start`: the processor's instructions, the cpus with their cores and memory nodes, the memory; from them the kernels, the default of `-t`, the cpu of every thread (`env_pin`), whether the expert stacks are copied and which form the weights get (`env_policy`), read-ahead of the chosen experts (`exp_ahead`); `q4asm env`. Linked last, as every `z*.s` file: no code before it moves |
| `src/kfile.inc`, `src/zk_avx.s`, `src/zk_avx2.s`, `src/zk_vnni.s` | Kernels for the weights in the layout of the file: Q8_0 rows and K blocks with AVX2 and with AVX-VNNI, K blocks with AVX. One source, assembled three times; each object exports the table of its kernels |
| `src/macos.s` | Only with `MACOS`: `os_call`, the macOS system call for each Linux call of the engine; thread start and signal trampoline |
| `tools/elf2macho.py` | The linked ELF file as a static Mach-O executable |
| `tests/darwin_emu.s` | A stand-in for the macOS kernel on Linux (the build `q4asm-macemu`) |
| `gpu/q4g.c`, `gpu/q4g.cl` | A program of its own, not part of q4asm: the forward pass on an integrated GPU through OpenCL (`make q4g`). `gpu/first/` is the record of an earlier design that was slower; it is not built |
| `a64/` | The AArch64 port, as far as it goes ([arm64.md](arm64.md)): the files have the names of those of `src/` they follow; `a64/defs.inc` names the registers. `make q4asm-a64`, `make check-a64` |
| `tests/` | Reference scripts (gguf-py), the llama.cpp reference tool `ref.cpp`, checkers `fwd_check.py`, `fwd_route.py`, `tok_check.py` |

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
| T-TOK | Tokenizer on 32 texts (Turkish, code, white space, numbers, CJK, emoji, long pieces without a break) | llama.cpp tokenizer (`build/ref ... tokens`) | `make check-tok` |
| T-TOKFILE | Tokenizer on a vocabulary the test writes (bytes, learned merges, whole words, contractions, runs of digits, keys that share a hash slot, in the table and not, characters of every class and length) and 81 texts, among them pieces longer than the merge table and bytes that are no UTF-8 | A tokenizer in Python written from the pre-tokenizer's expression and the definition of BPE (`tests/tokfile_check.py`), for the 76 texts that are UTF-8; for the five that are not, and for all, the recorded checksum of the x86 engine's ids | `make check-tokfile` (x86 engine, with the checksum); `make check-a64` runs it for the AArch64 port beside the x86 engine (on an AArch64 machine: against the checksum alone) |
| T-CHAT | `q4asm render`: the prompt of 33 requests, some in three JSON spellings; `q4asm toolcall`: which of 60 parameter values become JSON | The chat template of the model file rendered by jinja2; hand-written expectations from llama.cpp's rule ([D11](decisions.md#d11)) | `make check-chat` |
| T-SPEC | Greedy generation with 1, 2, 3 and 4 drafts per round, with `-s auto` and with `-s gain` against none, seven prompts, one beyond 2051 tokens: tokens, logits of a later position, pooled keys | q4asm without drafts (which T-FWD* tie to llama.cpp) | `make check-spec` |
| T-TWO | Two sequences in one pass, three pairs of prompts: `gen2` (the prompts and then the generation in passes for both sequences) and `gen2s` (a pass for each sequence in turn) print the same ids and the same checksums of both states | The ids of `-s 0 gen` for each prompt (`tests/two_check.py`) | `make check-two` |
| T-BATCH | The logits of 48 tokens run one at a time, 5 at a time and 16 at a time are the same bit for bit (kernels for several activations, state sets) | q4asm one token at a time (which T-FWD* tie to llama.cpp) | `make check-batch` |
| T-PPL | Perplexity of a 2600-token text and agreement on the most likely token | llama.cpp with batches of 8 and of 256 (`build/ref ... argmax`) | By hand: `tests/nll_check.py`, result in [plan.md](plan.md); not in `make check` (it writes a 2.6 GB dump) |
| T-SRV | The server over HTTP: routes, stream against non-stream, limits, seeds, UTF-8, tool calls, reasoning on request, cache and checkpoints, and about 45 malformed or hostile requests after which the server must still answer | The protocol and the answers expected from the model | `make check-srv` |
| T-AGAIN | A request asked again of a server with each of `-s 0`, `-s 3`, `-s auto` and `-s gain`: the same answer both times and as without drafts, and the second answer mostly accepted drafts (the copy from what was generated before); skipped without `MTP` | q4asm without drafts (which T-FWD* tie to llama.cpp) | `make check-again` |
| T-ARGS | 55 command lines: every option alone, with its value and no command, the options without a value as the last word, no command, an unknown one; and complete lines, every option directly before the command among them | The usage text and exit status 1, never a signal; for the complete lines exit status 0 and the size of the command's output (`tests/args_check.py`) | `make check-args` |
| T-GGUF | 29 model files with one fault each (lengths, counts and offsets past the end or wrapping, alignment, tensor types, data outside the file, tokenizer sizes, tensor shapes): the message and exit status 1, never a signal | The fault each file was written with (`tests/gguf_check.py`) | `make check-gguf` |
| T-KFILE | Products of Q4_K, Q5_K, Q6_K and Q8_0 rows read in the file's form (a matrix, one handed out in chunks, a stack of three), with 1 to 40 activations and 1, 2 and 4 threads, by the kernels of every level the processor has (`Q4ASM_ISA`, with `Q4ASM_MEM=file`: the stacks stay in the mapped file, the K matrices are copied as they are) and by the AArch64 port: the results, a batch against single products bit for bit, the same bits with every thread count, level and binary | NumPy on the weights as gguf-py dequantizes them, the activation quantized as `act_q8k` and `act_q8` define it (`tests/kfile_check.py`); the recorded checksum of the outputs | `make check-kfile`; `make check-a64` runs it for the port beside the x86 engine (on an AArch64 machine: against the checksum alone) |
| T-LORA | GGUF F16/F32/BF16 adapters, arbitrary ranks, stacked and scaled adapters, expert row ranges, embedding lookups, convolution weights, and invalid pairs against independent NumPy calculations | NumPy | `make check-lora`; `make check-a64` runs it for the AArch64 port and, on an x86-64 machine, beside the x86 engine, asking for the same bits |
| T-ISA | Every choice of kernels (`Q4ASM_ISA`: avx, avx2, vnni, as far as the processor goes) and of the form of the weights (`Q4ASM_MEM`: copy, file) gives the same products: a file with one matrix of each of Q8_0, Q4_K, Q5_K, Q6_K, four stacks of experts and a Q8_0 matrix whose rows are not whole blocks of 256; then the logits of 48 tokens of the model with the kernels of each level and the experts in the file | NumPy on the blocks decoded as the GGML formats define them, with the activation quantized as the engine does; among the choices and against the machine's own, the same bytes (a stack of Q8_0 experts: among the choices with the same copy) | `make check-isa` (`tests/isa_check.py`) |
| T-LIVE | `tests/bench_live.py`, the benchmark of requests that arrive while others run, against itself: its arithmetic, its request path against a stand-in for the server, its file of rows and its table (`make check-live`, no model) |
| T-MACEMU | The macOS build's engine (`MACOS`) with `tests/darwin_emu.s` in the place of the kernel: the checks of this table that this machine can run, and the tokens and state checksum of `gen` | The same checks' oracles; for `gen`, the Linux build | `make check-batch check-two check-srv Q=./q4asm-macemu`; state in [machines/mbp2019.md](machines/mbp2019.md) |
| T-MACHO | `q4asm-macos` is a Mach-O file the 10.14.6 kernel's loader rules accept: page zero, one readable and executable segment at the start of the file, page-aligned segments, the entry point in an executable segment | `llvm-objdump --macho --private-headers` and the rules in `mach_loader.c` | By hand; state in [machines/mbp2019.md](machines/mbp2019.md) |
| T-MAC | The program on the MacBook itself | The outputs of the Linux build for the same commands | Not run yet: steps in [machines/mbp2019.md](machines/mbp2019.md) |

Test IDs are stable: keep an ID when a test moves or is renamed, retire it explicitly, never
reuse it. They are separate from rule IDs (R*) and milestone IDs (M*).

`make check` runs T-LIVE, T-ARGS, T-GGUF, T-LIST, T-DEQUANT and T-LINEAR on written files, T-EXP, T-MATH, T-LORA, T-KFILE, T-TOKFILE, T-ISA, T-TOK, T-CHAT, T-FWD*, T-BATCH, T-TWO, T-SPEC, T-SRV and T-AGAIN and fails on any mismatch (about
25 minutes; T-SRV starts a server of its own on port 8197, `PORT=` changes it). T-LIST,
T-DEQUANT and T-LINEAR on the model's own files are not in it; see [plan.md](plan.md). Neither is T-CTX
(`make check-ctx`, a conversation beyond 98,304 tokens, about 25 minutes): run it when
the context limit or anything sized by it changes.

Reference data: `tests/ref.cpp` built against the libraries of a llama.cpp tree that
implements the architecture (`make build/ref`, the tree is `W` of the Makefile) produces token ids, logits and every named intermediate tensor for a token list;
`make refs` writes `build/ref1` and `build/ref5` (it loads the model in llama.cpp, about
two minutes). `make check-fwd` runs T-FWD1, T-FWD5 and T-FWD5F against them. The other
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
  whose experts stay in the file.)
- Code placement: the kernels of `src/qdot.s` and the code around them were measured where
  they lay, to the byte, last at `74a29ad` ([D86](decisions.md#d86)). The commit after it,
  `d279755`, moved them without a measurement on record ([D89](decisions.md#d89)); what is
  kept since is the layout of `d279755`, and since D89 to whole pages behind `src/main.s`. A change for another machine goes into a `z*.s` file (linked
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
| `make check` as the single check command | Accepted | This guide, Verification | Requirement accepted; the target is not written |
| Requirements owners (SPEC.md, plan.md) | Accepted | Answer at setup | Mathematics and milestones |
| Decision record | Accepted | [decisions.md](decisions.md) | Significant trade-offs only |
| Own git repository | Accepted | [D4](decisions.md#d4), [D23](decisions.md#d23) | Created 2026-12-07; on GitHub since 2026-12-08 |
| Goal order: correctness, then llama.cpp speed | Accepted | [D3](decisions.md#d3) | Whole program |
| Default workflow routing | Accepted | This guide, Workflow routing | Development tasks in this directory |
| In-program timer and benchmark command | Proposed | perf-review PERF-004 | Speed work only; blocks nothing now |

Documentation coverage: every baseline topic has a source above. Gaps: no glossary (terms
are defined in SPEC.md where used); no saved build line for the reference tool; no check
catalog until `make check` exists.
