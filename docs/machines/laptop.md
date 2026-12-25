# The laptop

The record of the second machine the engine runs on: what the program finds there and
takes, what the former branch `laptop` measured, the GPU program, and what has been
verified on it. It owns the numbers it quotes. The engine was not tuned here as it was on
the server ([dl360p.md](dl360p.md)); this page says what is known and what is not.

Until 2026-12-24 the engine for this machine was the branch `laptop`, cut from `main` at
`fa0f1f3` (2026-12-10). It is merged into `main` ([D87](../decisions.md#d87)): what the
branch fixed in its source, the program now finds when it starts.

## The machine

| | |
|---|---|
| Processor | Intel Core Ultra 5 225H (family 6, model 197, stepping 2, microcode 0x122): 4 performance cores (cpus 0-3), 8 efficiency cores (cpus 4-11), 2 low-power efficiency cores (cpus 12-13); one hardware thread a core |
| Vector instructions | AVX2, FMA, F16C, BMI2, AVX-VNNI. No AVX-512 |
| Memory | 32 GB (the system reports 31,574 MiB), one memory node |
| Graphics | Intel Arc 130T, integrated: its memory is the machine's |
| Clocks | performance cores up to 4.9 GHz, efficiency cores up to 4.4 GHz, the low-power cores up to 2.5 GHz; the lowest 0.4 GHz. Under a long load of all cores the machine held its performance cores at 1.4 to 1.8 GHz while the efficiency cores stayed at 4.3 GHz (2026-12-11, power profile "balanced") |
| Caches | of cpu 0, a performance core: L1 data 48 KB, L1 instruction 64 KB, L2 3,072 KB of its own, L3 18,432 KB shared by cpus 0 to 11; the low-power cores do not share the L3. Over the machine `lscpu` reports 22 MB of L2 in 7 instances. How they divide, as `/sys/devices/system/cpu/cpu*/cache/index*` says it (read 2026-12-25): each performance core has an L2 of 3,072 KB; the efficiency cores share two L2 of 4,096 KB, one for cpus 4-7 and one for cpus 8-11; the two low-power cores share one of 2,048 KB and have no L3. Every efficiency and low-power core has an L1 of its own, 32 KB for data and 64 KB for instructions |
| System | Linux (Manjaro, kernel 7.3.9); transparent huge pages `always`, so a private copy of weights gets them without the engine asking (rejected on the server because of its two memory nodes, [hardware.md](../hardware.md); not measured here) |
| Tools | GNU assembler and linker 2.47, GNU Make 4.4.1, g++ 16.2.1, Python 3.13.12 |
| Other settings | no hardware threads (`smt/control`: `notsupported`); `perf_event_paranoid` 2 |

## What the program finds and takes

`./q4asm env` here (2026-12-24):

    processor: AVX2 and AVX-VNNI
    kernels:   vnni (kfile.inc)
    memory:    31574 MiB
    weights:   decided when a model is loaded, by its size
    nodes:     1
    threads:   12
    cpus:      0 1 2 3 4 5 6 7 8 9 10 11 12 13

| | What it takes | Where that comes from |
|---|---|---|
| Kernels | Q8_0 rows through `vpdpbusd` on values stored plus 128, K blocks 32 weights a step, on the blocks as the file holds them (`src/kfile.inc`, assembled by `src/zk_vnni.s`) | The kernels of the branch (2026-12-11). They are the methods the engine had at `fa0f1f3`: one pass of a row for up to four activations, then passes over the rows in the cache. The server's later kernels for a round of drafts and for batches ([D68](../decisions.md#d68) to [D76](../decisions.md#d76)) are not carried over to 256 bits |
| Weights | The private copy is 2.31 GiB; the expert stacks, 20.44 GiB, stay in the mapped file | Memory is below 1.5 times the copy of all weights (34.1 GiB for 22.74). The branch had found that the whole copy does not fit beside a desktop |
| Threads | 12 by default: every core but the two low-power cores, thread i on cpu i | The branch pinned by the same table and was run with 12 threads. `-t 14` uses all cores |

Limits are the server's, where the branch had its own: 128 tokens a batch (the branch:
256), 16 checkpoints and 4 kept conversations (the branch: 8 and 2, because a checkpoint
is 63 MB). The memory for them is taken when they are used.

One finding of the branch that the program does not act on: under a long load of all
cores this machine holds its performance cores at 1.4 to 1.8 GHz while the efficiency
cores stay at 4.3 GHz (measured 2026-12-11, power profile "balanced"). The branch had a
switch, off by default, that put the first threads on efficiency cores; it is gone.

## The GPU program

`gpu/q4g.c` and `gpu/q4g.cl` are a program of their own in C and OpenCL, not part of
q4asm: all 40 blocks of a batch as one chain of kernels on the integrated GPU, with one
wait. Build it with `make q4g` (a C compiler and the OpenCL library; the program is
`build/q4g`, its options are at the top of `gpu/q4g.c`). The engine does not start it and
does not choose it: it is a tool for processing a prompt, and `-k` writes the state after
the prompt as a file of kept conversations for `q4asm serve -k`.

What the branch measured (Arc 130T, quiet machine, from its commits of 2026-12-11 to
2026-12-13):

| | |
|---|---|
| A pass of 512 tokens, warm | 1.40 s, 365 tokens/s (204, then 303, at the two commits before) |
| 3,942 tokens in batches of 1,024 | 11.7 s, 336 tokens/s |
| The CPU engine of the branch on the same prompt batches, 12 threads | 89 tokens/s |
| Perplexity against the CPU engine on the same ids | equal within one standard error (3,941 positions); the same most likely token at 92% |
| One token a pass | 5 tokens/s: generation stays on the processor |
| `-g`: greedy generation with drafts copied from the longest earlier match | 32 to 107 tokens/s on edits of existing text, 4 to 7 on new text (a measuring mode: no sampling, template or stop tokens) |

Not checked since the merge: that a file written by `q4g -k` is read by the `serve -k` of
this build. The program wrote it for the branch's engine, whose kept conversations had 8
checkpoints where `main` has 16, and `main` has moved 44 commits since.

`gpu/first/` holds the first design (`zgpu.s`, `q4gpu.c`): the GPU took a share of the
rows of single products. It was 30% slower end to end and was off unless a file existed.
It is kept as the record of what did not work and is not built; the places where it was
called from `blas.s`, `model.s` and `thread.s` are not in `main`.

## What is verified

All of it on 2026-12-24, on this machine, with the build of [D87](../decisions.md#d87),
while a second working session ran its own checks of the model on the same machine: the
results below are about correctness, none is a measurement of speed.

| Check | What ran | Result |
|---|---|---|
| Placement | `nm` of this build against the build of `d279755`; the sizes of `.text` in `blas.o`, `model.o`, `thread.o` | no symbol of `.text` moved; data 8 pages on |
| T-ISA | `make check-isa`: the file of small matrices with avx, avx2, vnni and copy, file; the logits of 48 tokens with each level | passes; the same bytes |
| Batches across the kernels, by hand | The logits of 48 tokens (47.7 MB): vnni with batches of 16, 1 and 5; avx2 with 16 and 48; avx with 16 and 1 | seven files, the same bytes |
| T-GGUF, T-LORA, T-CHAT | `make check-gguf check-lora check-chat` | 29 of 29 files; all adapter cases; 0 failed |
| T-BATCH | `make check-batch` | every comparison but the last passes (batches of 1, 5, 16, 48, and 100 tokens one at a time, as 64 + 36 and as one batch). The last, with `-P`, was stopped: it copies 11 GiB of lookup tables, which this machine did not have free |
| T-TWO | `make check-two` | 3 of 3 |
| T-SPEC | `make check-spec` | 75 cases, 0 failed |
| T-AGAIN | `make check-again` | skipped by the test itself: it needs a draft head (`MTP=`), and there is none on this machine |
| T-SRV | `make check-srv PORT=8198`, then the same with the client's timeout raised from 300 s to 1,500 s (a copy of the test outside the repository) | **does not pass here.** As it is written, the first 50 cases pass and the prompt of 7,041 tokens does not answer within the client's 300 s; the comparison of the sampler and the three restarts from the file of kept conversations pass. With the timeout raised, 111 of the 115 cases of the main part pass and four fail, each on a time limit of the test: `/health` during a long prompt after 16.9 s (5 allowed), a prompt of 626 tokens after 77 s (the client waits 60), and the server answering again 11.1 s and 14.7 s after a client left (8 allowed). The machine was short of memory during that run and read the experts from the disk: prompts ran at 7 to 15 tokens a second |
| T-MACEMU, by hand | `q4asm-macemu` (the engine of the macOS build through `tests/darwin_emu.s`): the logits of 48 tokens with `Q4ASM_ISA=avx2`, the kernels the MacBook gets, in batches of 16 and of 1, and with this machine's own kernels; `gen 24` with `Q4ASM_ISA=avx2`; `make check-two Q=./q4asm-macemu` | the three files have the bytes of the Linux build's file; the token ids, draft counts and state checksum of the Linux build; T-TWO 3 of 3, with the state checksums of the Linux build |
| T-MACHO | `llvm-objdump --macho --private-headers q4asm-macos` | five segments; the entry point of `LC_UNIXTHREAD` is `env_start` |
| T-TOK, T-FWD1, T-FWD5, T-FWD5B, T-FWD5F | need a llama.cpp tree that implements the architecture | **not run**: there is none on this machine |
| The private copy of every matrix on the model | needs 34 GiB | **not run** (the server's arrangement; T-ISA runs it on a small file) |
| Speed | the branch's build and this one in turn; the three kernel families in turn | see [Speed](#speed): no slower than the branch's build; the families equal in generation; the measurement of prompts is not settled |

### After the merge of the AArch64 branch

On 2026-12-24, with the build of [D89](../decisions.md#d89) and the build before it
(`8646976`) beside it.

| Check | What ran | Result |
|---|---|---|
| Placement | `nm` of the two builds | code before `src/main.s` did not move; code behind it moved by one page, constants by one or two, data by two; five symbols of `src/main.s` itself moved otherwise |
| The two builds | the logits of 48 tokens, 16 a batch; `gen 48` | the same 47.7 MB; the same state |
| T-ARGS, T-GGUF, T-LIST, T-DEQUANT, T-EXP, T-MATH, T-LINEAR, T-LORA, T-TOKFILE, T-LIVE | their `make` targets, with gguf-py installed as a package | pass |
| T-KFILE | `make check-kfile` | 1,257 products; the same bits with avx, avx2 and vnni kernels and the checksum recorded for the port; fails on each of four faults put in |
| `make check-a64` | the port assembled by the cross binutils 2.47 and run by `qemu-aarch64-static` 11.1.4, the x86 engine beside it | passes; T-KFILE: 1,659 products, a product of K rows with the same bits in its four runs (three levels of the x86 engine and the port) |
| T-ISA, T-CHAT, T-TWO | `make check-isa check-chat check-two` | pass; 0 failed; 3 of 3 |
| T-BATCH | its commands but the one with `-P` | the same logits for batches of 1, 5, 16, 48, and for 100 tokens one at a time, as 64 + 36 and as one batch |
| The macOS layer | `q4asm-macemu`, the logits of 48 tokens with `Q4ASM_ISA=avx2` | the bytes of the Linux build |
| T-SPEC | `make check-spec` | 75 cases, 0 failed |
| Speed of single products | `bench-mv`, the two builds in turn, ten rounds, six products | no difference beyond the spread of either build (the medians differ by 0.1% to 4%, in both directions); the table is in [D89](../decisions.md#d89) |
| T-SRV | started against the merged build | **not run**: stopped after seven minutes, before it reported anything, at the owner's word (the machine could not be used while it ran) |
| T-TOK, T-FWD*, T-AGAIN | as above | not run, for the reasons above |

### After the changes of 2026-12-25

The build of [D90](../decisions.md#d90), 306,688 bytes, on 2026-12-25, before it was
committed. **Nothing ran with the model:** heavy runs keep the owner from using this
machine, so only the checks without a model were run, at low priority.

| Check | What ran | Result |
|---|---|---|
| T-PLACE, T-LIVE, T-ARGS, T-GGUF, T-LIST, T-DEQUANT, T-EXP, T-MATH, T-LINEAR, T-LORA, T-KFILE, T-TOKFILE, T-ISA on the written file, T-IO, T-ABS, T-MACHO, T-MACEMU, T-MACENV, T-MAKE | `make check-nomodel` | passes: T-ARGS 225 of 225, T-GGUF 148 of 148, T-KFILE 1,257 products with the recorded checksum, T-TOKFILE 86 texts and three vocabularies refused, T-IO 25 of 25, 408 code symbols where `tests/place.txt` has them |
| The port | `make check-a64`, cross binutils 2.47, `qemu-aarch64-static` 11.1.4, the x86 engine beside it | passes: T-GGUF 41 of 41 files, T-KFILE 1,659 products, T-TOKFILE the same ids in both builds, T-IO 25 of 25 |
| T-TOK, T-FWD*, T-ISA on the model, T-CHAT, T-BATCH, T-TWO, T-SPEC, T-SRV, T-AGAIN | need the model, some of them a llama.cpp tree or a draft head too | **not run** with this build; so the forward pass, the tokenizer on the model's vocabulary and the server are not checked since these changes |

## Speed

Measured on 2026-12-24 with the build of [D87](../decisions.md#d87), next to a desktop
with a browser, 9 to 14 GB of the memory in use by other programs. The model's files are
larger than the memory, so how much of them the page cache holds decides more than the
kernels do: the same generation run three times after another program had used the disk
took 62, 28 and 17 thousand Mcycles. Numbers below are from runs in turn, the order
turned every round.

**Against the branch's build** (`laptop` at `bd6beaa`, built from a clean checkout and
run with `-t 12`; this build with what it finds itself). Seconds for the whole command,
its start included, three rounds:

| | The branch's build, `-t 12` | This build |
|---|---|---|
| `fwd` of 48 tokens | 3.9, 6.2, 8.2 | 3.7, 5.0, 4.9 |
| `fwd` of 677 tokens, one token a pass | 82.4, 61.7, 67.9 | 63.7, 60.8, 56.7 |
| `gen 48` (the two builds draft differently) | 12.3, 13.4, 7.9 | 11.8, 14.8, 5.8 |

Without `-t 12` the branch's build starts 24 threads, the server's number, on 14 cpus:
the `fwd` of 48 tokens then takes 62.5 s. This build starts 12.

**The three kernel families, one product at a time** (`bench-mv`, which keeps the disk
out: Mcycles of the product's jobs for each MB of weights, the median of three; less is
better), with 128 activations as in a prompt batch:

| Weights | `Q4ASM_ISA=avx` | `avx2` | `vnni` (what this machine gets) |
|---|---|---|---|
| Q8_0, `attn_q` (16.8 MB) | 1.19 | 1.48 | 1.06 |
| Q8_0, `ffn_up_shexp` (1.1 MB) | 1.50 | 1.66 | 1.28 |
| Q4_K expert stacks | 3.20 | 3.29 | 3.27 |
| Q5_K expert stacks | 3.62 | 3.46 | 3.42 |
| Q6_K expert stacks | 3.42 | 2.92 | 2.97 |

With 16 activations and with one the three are within the spread of the runs of each
other, but for Q8_0 with 16, where `avx2` is behind as above (0.19 and 0.24 against 0.16
and 0.21). So AVX-VNNI is the right choice here: 11% and 15% fewer cycles on the Q8_0
matrices of a prompt batch, the same or fewer on the experts. **The Q8_0 kernel without
VNNI is slower than the AVX kernel on this processor**, by 24% and 11%; eight of the
twelve threads run on efficiency cores here, so that says little about a processor
without them ([mbp2019.md](mbp2019.md#not-done)).

**Generation**, `gen 96` with drafts, the page cache warm (the same command again and
again), eight rounds; Mcycles of the passes:

| | Median | Least | Most |
|---|---|---|---|
| `avx` | 14,294 | 13,919 | 14,964 |
| `avx2` | 14,303 | 14,126 | 16,166 |
| `vnni` | 14,116 | 13,844 | 14,488 |

The three are equal in generation.

**A prompt of 677 tokens in batches of 128**, six rounds: `avx` 38,808 to 82,807 Mcycles
(median 51,188), `avx2` 48,083 to 76,205 (68,980), `vnni` 38,892 to 102,934 (63,210).
This is not settled: a prompt of that length chooses most of the experts, 20 GiB, which
the page cache did not hold beside the other programs, and the runs differ by more than
the families do. The least of each is what the processor needs with nothing to wait for:
`avx` and `vnni` the same, `avx2` 24% more, as the single products say.

## Not done

- The prompt batches on a machine whose page cache holds the experts (nothing else
  running), and tokens per second against the branch's 89 on batches of 256: `main` has
  batches of 128.
- The kernels of D68 to D76 for AVX2 and AVX-VNNI.
- Whether 12 threads is the best number here, and where the main thread should run.
- `q4g -k` with the `serve -k` of this build.
- The checks with the model on the build of [D90](../decisions.md#d90).
