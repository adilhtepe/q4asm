# The MacBook Pro of this branch

Branch `mbp2019`: the `laptop` branch plus a build of the engine for one MacBook Pro. This
page is the record of that machine, of what the build does differently for it, and of what
has been verified. It owns the numbers it quotes.

**State (2026-12-24): the program has not run on the MacBook yet.** It is built and
checked on the development laptop (Linux), where a stand-in for the macOS kernel runs the
macOS layer. The first run on the MacBook is test T-MAC, [below](#on-the-macbook).

## The machine

From a photograph of the machine's "About This Mac" window (2026-12-24). The window gives
the system, "2.4 GHz Intel Core i5", the memory and the graphics; the processor model and
its instruction sets are inferred from those (the only 13-inch MacBook Pro with that
processor speed and Iris Plus Graphics 655) and were not read from the machine.

| | |
|---|---|
| Model | MacBook Pro, 13-inch, 2019, four Thunderbolt 3 ports (the configuration with a 2.4 GHz Core i5 and Iris Plus Graphics 655) |
| Processor | Intel Core i5-8279U (Coffee Lake, 2019), 2.4 GHz: 4 cores, 8 hardware threads |
| Vector instructions | AVX2, FMA, F16C, BMI2. No AVX-512 and no AVX-VNNI |
| Memory | 8 GB LPDDR3-2133 |
| Graphics | Intel Iris Plus Graphics 655, 1536 MB taken from the same 8 GB |
| System | macOS Mojave 10.14.6 (kernel xnu-4903.270.47) |

The model, for scale: its two files are 33.7 GiB, four times the memory.

| Part of the model | Size | Read by a token |
|---|---|---|
| Expert stacks (gate, up, down; 256 experts in each of 40 blocks) | 20.4 GiB | 8 experts a block: 0.65 GiB, others for every token |
| N-gram embedding table (`per_layer_token_embd`) | 10.7 GiB | a few rows |
| Everything else (attention, shared experts, mixers, output layer, embeddings) | 2.3 GiB | all of it |

## What follows from the system

**macOS has no system call interface a program may rely on, and the engine has no libc
([R1](standards.md#r1)).** Apple asks programs to call the system through its library.
This build does not: it is made for one release of the system, 10.14.6, and uses the
system calls of that kernel directly, with the numbers and layouts of its published
sources. It will not run on another release without being looked at again: the calls
that start threads and the form of the signal return are private to the system's own
library and are not kept the same between releases.

**The engine is the Linux program.** Assembled with `MACOS`, the mnemonic `syscall` is a
macro (`src/defs.inc`): every one of the 81 system call sites of the engine becomes
`call os_call`, and `os_call` (`src/macos.s`) makes the macOS call that does the same.
Nothing else in the engine knows about the system. What `os_call` translates:

| Linux | macOS 10.14.6 | What differs |
|---|---|---|
| read, write, close, munmap, getpid, socket, listen, ftruncate, rename, unlink, exit_group | the same calls | the number |
| open | open | the bits of `O_CREAT`, `O_TRUNC`, `O_CLOEXEC` |
| fstat | fstat64 | the layout: the size is at 96 and the modification time at 48, not at 48 and 88 |
| mmap | mmap | the bit of `MAP_ANONYMOUS` |
| madvise | madvise, once for every 128 KiB | this kernel reads ahead one cluster for a call, see [below](#what-follows-from-8-gb); advice other than WILLNEED is dropped |
| clone | bsdthread_register (once), bsdthread_create | the thread starts in a routine of the layer, which puts it where `clone` would have: after the call, on its own stack, with the result 0 |
| futex wait, wake | ulock_wait, ulock_wake | the same compare-and-wait on a 32-bit word |
| sched_setaffinity | none | macOS does not pin threads |
| rt_sigaction, rt_sigreturn | sigaction, sigreturn | a trampoline of the layer calls the handler and returns the kernel's token |
| gettid, tgkill | none | the workers block SIGINT and SIGTERM, so the main thread gets them |
| setsockopt, bind, sendto, recvfrom | the same calls | option numbers, the first two bytes of a socket address, the bit of `MSG_DONTWAIT`; there is no `MSG_NOSIGNAL` |
| shutdown of the listening socket | shutdown, then close | macOS refuses to shut down a socket that is not connected; closed, the descriptor makes poll and accept return at once, as the shutdown does on Linux |
| time, clock_gettime | gettimeofday | one call gives the wall clock and `mach_absolute_time`, the monotonic clock |

An error comes back as Linux gives it (a negative number); `EAGAIN`, the one the engine
tests for whose number differs, is translated.

**The file is a static Mach-O executable made from the ELF file.** The program is linked
by GNU ld as on Linux, for fixed addresses. `tools/elf2macho.py` keeps every segment at its
address and its place in the file and writes a Mach-O header over the ELF header, with
what the kernel's loader asks for (`bsd/kern/mach_loader.c`): a page zero that cannot be
accessed, one readable and executable segment at the start of the file, page-aligned
segments, and `LC_UNIXTHREAD` with the entry point. There is no dynamic linker and no
library: the kernel starts the program with the arguments on the stack as Linux leaves
them. The program is built on Linux; nothing has to be installed on the MacBook.

## What follows from the processor

**AVX2 without VNNI.** The Q8_0 rows of this branch are stored as `u = w + 128` for
`vpdpbusd`, which the i5-8279U does not have. With `NOVNNI` the same rows are multiplied
with `vpmaddubsw`: `w` is taken back, its sign goes to the activation and `|w| <= 128` is
multiplied, which cannot saturate (2 x 128 x 127 < 32768). The block sums are the same
integers for every activation the quantizer makes of finite values, so the results are
the same bit for bit. (An activation byte of -128, which only a block with a NaN, an
infinity or nothing above 4e-37 gets, is multiplied as the kernel of `main` multiplies
it, not as `vpdpbusd` does.) The kernels of the K formats were AVX2 already.

**Four threads, not pinned.** One thread per core is the default of this build (`-t`
changes it).

## What follows from 8 GB

**Nothing of the expert stacks is copied.** That is the `laptop` branch's arrangement and
the reason this branch starts from it: `main` keeps a private, rearranged copy of every
weight (20 GiB for the experts). Here the private copy is the 2.3 GiB every token reads;
with the state of the model the program holds 3.0 GiB of its own. What is left of the 8 GB
after the system holds the experts of the last tokens, as pages of the file.

**The chosen experts are read ahead.** A token needs 8 experts in each block, 2 MiB each,
and most are not in memory. Read by page faults, each of the four threads waits for the
disk a piece at a time. With `MACOS`, as soon as a pass has chosen its experts, the
engine tells the system which parts of the three stacks it will read (`exp_ahead` in
`src/model.s`: `madvise`, `MADV_WILLNEED`), and the system starts reading them while the
products are set up. No result changes.

How much that is worth on the MacBook is not known. Linux reads the whole range it is
told about. The kernel of 10.14.6 reads one cluster from the start of the range and
drops the rest: at most 1 MiB, and an eighth of that when the disk says it is
solid-state (`vm_map_willneed`, `vm_object_cluster_size`). The layer therefore gives the
advice once for every 128 KiB, about 140 calls for the experts of one token in one
block. The reads are asynchronous, so the whole of the chosen experts is asked for
before the first product needs it; what each call costs, and what the file system makes
of it, only the machine can show. `fcntl` with `F_RDADVISE`, which reads a whole range
of a file ahead in one call, is the thing to try there if this is slow.

**The integrated GPU is not used.** `gpu/q4g` gives the GPU every weight as a buffer in
memory, which is the whole model, and one token a pass was slower on the Arc 130T than on
its processor. The Iris Plus 655 shares the 8 GB.

## Numbers

Measured on the development laptop, not on the MacBook (2026-12-24): Core Ultra 5 225H,
4 threads, the build `q4asm-macemu`, inside a control group limited to 5,600 MiB for the
program and the pages of the model it has in memory (the MacBook's 8 GB less what the
system keeps), each run from a file cache without the model. The laptop's cores and its
disk are faster than the MacBook's (by how much was not measured): these numbers bound
what the MacBook can reach, and they show what the read-ahead is worth.

**Read-ahead.** `gen 40` after a prompt of 20 tokens, the two builds in turn, two runs
each; all four give the same tokens and the same state checksum. This is what Linux
makes of the advice; see above for why the MacBook's kernel may make less of it.

| | Time for the command | Cycles booked to the expert products |
|---|---|---|
| Experts read by page faults | 64.4 s, 65.0 s | 216 and 217 thousand million |
| Experts read ahead (`exp_ahead`, in pieces of 128 KiB) | 13.7 s, 13.8 s | 16.6 and 17.6 thousand million |

The cycles of the first row are not arithmetic: a thread that waits for a page is
counted as working.

**Server.** Two requests after a start from a cold cache (80 tokens each, temperature 0),
with read-ahead, for three values of `-s`:

| Drafts a round | Prompt of 44 tokens | Turkish prose, 80 tokens | Prompt of 40 tokens | Python and its explanation, 80 tokens |
|---|---|---|---|---|
| `-s 3` (default) | 7.4 s | 6.1 tokens/s | 7.0 s | 3.5 tokens/s |
| `-s 1` | 7.1 s | 6.2 tokens/s | 6.9 s | 3.7 tokens/s |
| `-s 0` | 7.2 s | 6.0 tokens/s | 6.7 s | 3.8 tokens/s |

The program holds 3.1 GiB of its own with drafts and 2.9 GiB without; the rest of the
limit, 2.6 to 2.8 GiB, is pages of the model. A draft is a further position in the pass
and reads its own eight experts a block from the disk, so here drafts are worth nothing
and cost nothing that this measurement resolves; the default stays. A start takes 3 s.
The server ends on SIGTERM as on Linux.

**A long prompt.** `gen 4` after a prompt of 1,290 tokens, which chooses most of the 256
experts of every block (20 GiB in all, far more than fits), the two builds in turn:

| | Time for the command |
|---|---|
| Experts read by page faults | 114 s, 146 s |
| Experts read ahead | 95 s, 130 s |

That is 9 to 14 tokens a second, the start of the program and the four tokens included:
long prompts are slow here, and read-ahead shortens them by 17% and 11%. The second pair
ran while other programs used the machine's memory.

What these numbers depend on: the first request of a server that ran next to other
programs reading the disk took four times as long (generation at 1.1 tokens/s). The
speed is the disk's and the memory's, not the processor's.

## Building and what is in the build

    make q4asm-macos        # on Linux: build/mac/*.o, build/mac/q4asm.elf, q4asm-macos
    make q4asm-macemu       # the same engine with tests/darwin_emu.s as the kernel (Linux)

`MACOS` selects the macro for `syscall`, `src/macos.s`, four threads and `exp_ahead`;
`NOVNNI` selects the Q8_0 block without `vpdpbusd`. Without them (`make`) the program is
the `laptop` branch's, byte for byte in code and data.

## On the MacBook

Copy `q4asm-macos` and the two model files (36.2 GB) to the MacBook. A file that came
through a browser or AirDrop is quarantined: `xattr -d com.apple.quarantine q4asm-macos`.
Then, in this order, so that a failure names the part that failed (each line's output on
the development machine is given by the same command with `./q4asm`):

    ./q4asm-macos list <split 1> <split 2> | md5        # open, fstat, mmap, write, exit
    ./q4asm-macos tokenize "Merhaba dünya" <split 1> <split 2>
    ./q4asm-macos -t 1 gen 8 "Merhaba" <split 1> <split 2>    # the kernels, one thread
    ./q4asm-macos gen 8 "Merhaba" <split 1> <split 2>         # threads: start, wait, wake
    ./q4asm-macos serve 8189 <split 1> <split 2>              # sockets; Ctrl-C: signals

`gen` prints the token ids, the draft counts and a checksum of the state; all three must
equal the Linux build's. The first tokens are slow: nothing of the model is in memory.

## What is verified

| Test | What ran | Result |
|---|---|---|
| T-MACEMU | `q4asm-macemu` (the macOS build's engine, the layer, and `tests/darwin_emu.s` as the kernel), 4 threads: `list` against the Linux build; `gen 48` and `gen 40` against the Linux build (token ids, draft counts, state checksum); the logits of 48 positions (`fwd -l`, batches of 1 and of 16) against the Linux build with its VNNI kernel, byte for byte (47.7 MB); `make check-batch check-two Q=./q4asm-macemu` (T-BATCH, T-TWO); the server answering requests and ending with exit code 0 on SIGTERM and SIGINT while it waits in `accept`, while it waits in `poll` (`-K`), and during a request | all the same; both checks pass; the server ends within a second |
| T-MACHO | `llvm-objdump --macho --private-headers q4asm-macos` (LLVM 23): header, the five segments, `LC_UNIXTHREAD` with the entry point, minimum version 10.14; read against the loader's rules | as required |
| Default build | Code and data of `./q4asm` compared with the `laptop` branch's build (`objcopy -O binary`, `cmp`) | identical |
| T-MAC | The program on the MacBook | **not run** |

`tests/darwin_emu.s` is written from the kernel's sources, not from `src/macos.s`: it takes
the macOS numbers, bits and layouts and refuses the Linux ones, returns errors the macOS
way, overwrites the registers the kernel overwrites, starts a thread with the registers
the kernel sets and no others, and checks the token of the signal return. It shows that
the layer is consistent with those sources and that the engine runs through it. It cannot
show that the kernel of the MacBook behaves as its sources read, that the loader accepts
the file, or how fast the MacBook's disk answers `MADV_WILLNEED`. Those are T-MAC.

**Review (2026-12-24).** A second reader, given the change and the kernel's sources and
not the author's view of it, read `src/macos.s`, `tools/elf2macho.py`, the kernel without
VNNI and `exp_ahead` against xnu-4903.270.47 and libpthread-330.250.2: every call number,
flag and layout, the return convention, thread start, signal delivery and return, the
clocks, the wait and wake calls, and the loader's rules for the file. Nothing was found
that would keep the program from loading or running. Five findings were corrected: the
read-ahead that the kernel cuts to one cluster (now advised in pieces); a signal that came
between the layer's own test and the call of `accept` and was lost (the socket is now
closed, which is the kernel's state); the bit-for-bit statement about the kernel without
VNNI (narrowed, above); the converter overwriting a first segment that held more than
headers (now refused); and comments. What the sources cannot say: whether the system's
closed policy extensions accept an unsigned static executable (the kernel itself asks for
no signature on this processor), and whether the internal disk is marked solid-state.

Not run for this branch: the reference checks against llama.cpp (T-TOK, T-FWD*), which
need a llama.cpp tree that is not on the development laptop, and T-CHAT and T-SPEC
through `q4asm-macemu`.

T-SRV through `q4asm-macemu`, with the corrected layer (2026-12-24), does not pass as it
is written, and cannot on the development laptop with four threads: its thresholds are
the server's. What ran, in three runs:

| Part of T-SRV | Result |
|---|---|
| The first 41 cases: routes, streaming, limits, seeds, UTF-8, tool calls, stop strings, the grammar of the tool list, the prompt cache and its checkpoints, two conversations in turn, a new conversation that goes back into a long one | pass, with the client's timeout raised from 300 s to 1,500 s: the prompt of 7,041 tokens takes 310 to 420 s here ("a minute and a half" in the test) |
| The next two cases (a third conversation that goes back to a pinned checkpoint, a request that goes back four turns; prompts of more than 8,000 tokens) | not run |
| A second connection during a long prompt | the short request goes first and the long one gives its answer: pass. `/health` answered after 18.7 s where the test allows 5: fail |
| Two and three requests at a time; a client that leaves | pass |
| The malformed and hostile requests | 53 of 54 pass. After a client left while its prompt was processed, the server answered again after 16.3 s where the test allows 8: fail |
| The requests saved by `-L`, the file of an idle server (`-K`), a kill and a restart from the file, SIGTERM, a second restart | pass |

Both failures are one fact: the server looks at its socket and at a client that has
left between the batches of a prompt, and a batch of 256 tokens takes 16 to 19 s here
where it takes 3 s on the server the test was written on. On the MacBook a batch will
take longer still.

`make check` as a whole has therefore not passed here. The Linux build its checks cover
is unchanged in code and data, and the macOS build's engine is compared with it as the
table says.

## Not done

- T-MAC, and with it the speed on the MacBook itself.
- Smaller prompt batches for this build, so that the server answers a second connection
  sooner; what size is right depends on the MacBook's disk and was not tried.
- The monotonic clock assumes `mach_absolute_time` counts nanoseconds, which holds on
  Intel Macs; if the call gives none, the wall clock is used.
