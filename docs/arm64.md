# The AArch64 port

The engine is x86-64 assembly ([R1](standards.md#r1)) and no line of it assembles for
another processor. `a64/` is the same program written again for AArch64 (ARMv8.2, GNU as),
file by file and routine by routine. It was begun on 2026-12-24 for one ARM server; this
page is its plan and its record. It owns the milestones of the port (A1 to A8) as
[plan.md](plan.md) owns those of the engine.

**State: milestones A1 to A3 and A5 of eight, and part (a) of A4.** The port reads model
files, prints their tensor table (`q4asm-a64 list`), dequantizes every element type
(`dequant`), has the exponential and the functions and vector helpers built on it
(`test-exp`, `test-math`), a thread pool, the product of a matrix with a vector
(`test-linear`) through the float kernel and through integer kernels for Q8_0, Q4_K,
Q5_K and Q6_K rows as the model file holds them, LoRA adapters (`--lora`,
`--lora-scaled`, `test-lookup`) and the tokenizer (`tokenize`). It has no kernels for
the private forms that `model_localize` writes, and does not run the model.

## The machine it was begun for

As the system reported it on 2026-12-24 (`lscpu`, `/proc/meminfo`). Names and addresses
are deliberately not here.

| | |
|---|---|
| Processor | ARM Neoverse-N1, stepping r3p1 |
| Cores | 2, one hardware thread each, one memory node (a virtual machine at a cloud provider) |
| Memory | 11.6 GiB, no swap. On that day 9.4 GiB of it were held by other programs of the machine and 1.2 GiB were available |
| Disk | 193 GB, 177 GB free |
| System | Ubuntu 26.04.1 LTS, Linux 7.0.0-1017-oracle aarch64; transparent huge pages `madvise` |
| Tools | GNU assembler and linker 2.46, GNU Make 4.4.1, g++ 15.2.0, Python 3.14.4 |

Processor flags: `fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp asimdhp cpuid
asimdrdm lrcpc dcpop asimddp`.

What the port will use of them: `asimd` (128-bit vectors for floats and integers; there
are no wider ones), `asimddp` (the dot product of bytes, `sdot` / `udot`: the multiply of
the integer kernels in one instruction), `fphp` and `asimdhp` (half floats, for the block
scales of Q8_0 rows and the attention caches, where the server uses F16C) and `atomics`
(compare-and-swap for the claim words of the thread pool).

**What this machine cannot do, whatever the port becomes.** The model is 36 GB of files.
Left in the mapped file as on the laptop ([machines/laptop.md](machines/laptop.md)), the expert stacks are 20.4 GiB that a
pass picks rows from; the copy of the other weights is 2.3 GiB, the state sets 1.1 GB,
and each token of context adds 22 KB. With 11.6 GiB shared with other programs the
weights of a pass come from the disk, not from memory, and two cores read what the
server reads with 24. No model file was found on the machine. The port was asked for
(2026-12-24) in that knowledge: it makes the engine run on AArch64, and it will run
the model at a useful speed only on an ARM machine with the memory for it.

## How the port is written

- **Same files, same routines, same order.** `a64/io.s` is `src/io.s`, `gguf_load` is
  `gguf_load`. A change to `src/` is carried over where it was made. What `src/` has in a
  file of its own only so that measured code keeps its place, the port has where it
  belongs: `out_write` and `die_flush` of `src/zzio.s` are in `a64/io.s`, the routines of
  `src/ztok.s` in `a64/tok.s`.
- **The registers keep their x86 names.** `a64/defs.inc` gives fifteen AArch64 registers
  the names of the x86-64 registers they stand for (`rdi` is `x0`, `rax` is `x6`, `rbx`
  is `x19`, ...), so that the contract above every routine ("rdi = path -> rax =
  address, clobbers rcx, rdx") is the one of `src/`, word for word, and a routine can be
  read beside its original. `rdi rsi rdx r10 r8 r9` are `x0` to `x5`: the arguments of a
  system call are in the same registers on both machines. `t0` to `t7` (`x10` to `x17`)
  are scratch: what x86 does with a memory operand in one instruction takes a register
  here, and any call may change them.
- **What has no counterpart, and what stands for it:**

  | x86-64 | AArch64 |
  |---|---|
  | `call` / `ret` with the return address on the stack | `bl` / `ret` with it in `x30`; a routine that calls another keeps `x30` on the stack |
  | `push` / `pop`, 8 bytes | 16 bytes a register (`PUSH`, `POP`, or pairs with `stp` / `ldp`): the stack pointer must stay 16-byte aligned |
  | `syscall` with the number in `rax` | the macro `SYSCALL <number>`; other numbers, and `openat` for `open` |
  | flags after every arithmetic instruction | only after `adds`, `subs`, `cmp`, `cmn`, `tst`; `jc` after `mul` is a test of `umulh` (`MULHI`) |
  | `div` (faults on 0) | `udiv` and `msub` (0 gives 0: every divisor is checked or known before) |
  | `rep movsb`, `repe cmpsb` | byte loops |
  | 8- and 16-bit register names | `ldrb` / `strb` / `ldrh` / `strh`; `out_char` and `str_eq` leave `rax` whole |
  | comments after `#` | `//` after an instruction (`#` begins an immediate) |

- **Messages, exit statuses and output are those of `src/`,** byte for byte, so the
  checks of the engine are the checks of the port. There are two exceptions while the port
  is not whole. The usage text names what the build has, and anything it has not (a
  command, or an option before the command such as `-s`) ends with that text and exit
  status 1. And since [D90](decisions.md#d90) `src/` reads its options in any order and
  strictly, while the port still reads `-t`, then `-b`, then the adapters, and the numbers
  of `-t` and `-b` up to the first character that is no digit: `-b 2 -t 2` ends with the
  usage text here and runs there, `-t 2x` runs here and ends with the usage text there. The
  port also takes up to 64 threads where `src/` takes 48.
- **Floats.** The vectors are 128 bits wide (`v0` to `v7` stand for `xmm0` to `xmm7`;
  where `src/` uses the 256 bits of a `ymm` register, two of them). Every operation is
  the one of `src/`, in its order, and none is fused into a multiply-add, although the
  processor could: a fused one rounds once instead of twice and gives other bits. So a
  value that is a number has the bits the x86 engine gives it (T-EXP and T-MATH ask for
  that). Where x86 picks one of two operands by a comparison (`vminss`, `vmaxss`: the
  second when either is a NaN), the port compares and selects too: `fminnm` and `fmaxnm`
  would answer otherwise for a signaling NaN. A NaN that an operation makes has another
  sign bit than on x86. Finite weights and activations make one only after an overflow
  (an infinity less an infinity), which the values of a model do not reach.
- **The thread pool is written anew.** `src/thread.s` is the most machine-bound file of
  the engine (written for the server's two memory nodes of twelve cores; since
  [D87](decisions.md#d87) `src/zenv.s` gives it the cpus of the machine it finds): shares and
  chunks tuned to the machine, threads without work fetching the weights of the next
  product, two helper threads for short calls, words laid out against one processor's
  prefetcher. It also takes for granted the
  order in which an x86 processor makes the stores of one thread visible to another,
  which an ARM processor does not keep. `a64/thread.s` has the same entry points with the
  same contracts on a plainer pool, in which every word that two threads read and write
  without a job between them is read with `ldar` and written with `stlr` or an atomic
  instruction; its head says how a job is announced and how rows are handed out. A row
  is the same whichever thread computes it, so the results do not depend on the pool.
- **Products.** `a64/blas.s` and `a64/qdot.s` follow their originals for what a product
  is (segments, activations, pairs, the row job, the float kernel) and leave out what
  `src/` does for its server between two products: the list for the idle threads, the
  timers per element type, the choice of chunks by the size of the job.
- **Integer kernels.** They form their sums of products with `sdot`: four bytes of
  weights and of the activation to one 32-bit sum, which is what `vpmaddubsw` and
  `vpmaddwd` leave in each of the four places of a vector in `src/`. The float
  operations on those sums are the ones of `src/` in its order, so a product has the
  bits it has there. The kernels for K-quant rows (`a64/qdotf.s`) are written anew: a
  block of 256 weights is unpacked once into sixteen registers, and then every
  activation of the segment is multiplied with it; the kernel for one activation is the
  kernel for several, called with one, so a batch has the bits of single products by
  construction. One difference from `src/` is known, in Q8_0 products: where `act_q8`
  writes -128 (the same bytes in both builds), `kern_q8` of `src/` multiplies a negative
  weight with it to a product of the wrong sign, |w| * -128, and `sdot` forms w * -128.
  `act_q8` writes -128 for a NaN, for an infinity, and for every value of a block of 32
  whose largest magnitude is above 0 and below 127 / FLT_MAX (about 3.7e-37): 127 / max
  overflows there. So the two builds differ for such blocks of finite values too; the
  results are below about 1e-33 in magnitude and neither is the product. (An
  independent review found the finite case: one row of weights -3 and +2 against
  activations of 1e-37 gives -8.06e-36 in `src/` and +1.61e-36 in the port, where the
  product is -1.6e-36. The K kernels have the same bits with such bytes.)
- **Not carried over:** the padding (`.skip`) that keeps code where it was measured on
  the server, and everything that places memory on two nodes.

## Building and running

    make q4asm-a64          # the binary: static, no libc
    make check-a64          # the checks below

On an x86-64 machine the Makefile assembles with the cross binutils
(`binutils-aarch64-linux-gnu`) and runs the binary with `qemu-aarch64-static`
(`qemu-user-static`); on an AArch64 machine it uses `as` and `ld` and runs the binary as
it is. `build/a64/run` is the command the checks start. The sources are assembled for
ARMv8.2 with the dot product (`-march=armv8.2-a+dotprod`): the thread pool of A3 (b)
uses the atomic instructions of ARMv8.1, the integer kernels of A4 `sdot`.

Where the port must write what the x86 engine writes (T-EXP, T-MATH, T-LINEAR, T-KFILE,
T-LORA, T-TOKFILE), `make check-a64`
on an x86-64 machine builds that engine and runs it beside the port. On an AArch64
machine it cannot be built, and the checksums of its output that the Makefile records
stand for it. The x86 engine chooses its kernels when it starts
([D87](decisions.md#d87)): T-KFILE runs it with the kernels of every level the processor
has, and the port must write the bits of each.

## Milestones

| | What | Files of `src/` (lines on `main` at `84d3c8f`) | Checks | State |
|---|---|---|---|---|
| A1 | Output, helpers, the GGUF reader, `list` | `io.s` (107), `util.s` (135), `gguf.s` (387), the entry of `main.s`, the type tables of `blas.s` | T-GGUF for the 24 files read with `list`; T-LIST on files written by the test | **Done 2026-12-24**, under emulation |
| A2 | Dequantization of the eight element types, `expf`; `dequant`, `test-exp` | `dequant.s` (320), `math.s` (53) | T-DEQUANT on a file written by the test, bit for bit against gguf-py; T-EXP against NumPy, and the bits of the x86 engine | **Done 2026-12-24**, under emulation |
| A3 | (a) The functions built on `expf` and the vector helpers, with a command that writes their values, `test-math`, in both builds. (b) Threads, products, the float kernel; `-t`, `-b`, `test-linear`, `test-linear-at`. (c) Adapters; `--lora`, `--lora-scaled`, `test-lookup` | (a) `math2.s` (206), `vec.s` (247). (b) `thread.s` (830; not line by line, see below), `blas.s` (602), the row job and the float kernel of `qdot.s`. (c) `lora.s` (889), and what it needs of two files that come later: the number routines of `json.s` (A8) and the names of the tensors with `model_lora_kind` of `model.s` (A6) | (a) T-MATH against NumPy, and the bits of the x86 engine. (b) T-LINEAR on a file written by the test; T-POOL. (c) T-LORA, and the bits of the x86 engine | **Done 2026-12-24**, under emulation |
| A4 | (a) Quantizing an activation, the kernel for Q8_0 rows, the kernels for Q4_K, Q5_K and Q6_K rows in the form of the model file, the kernels for several activations, with `sdot`. (b) The private forms that `model_localize` writes (the K blocks with interleaved weights, the rearranged Q8_0 rows, the 6, 5 and 4-bit rows) and their kernels | (a) `act_q8`, `act_q8k`, `kern_q8`, `kern_float_m` and the path of `mv_rows` for several activations of `qdot.s`; the kernels for K rows in the file's form, which the port has in `a64/qdotf.s` (on the branch the port was begun on they were `src/qdotf.s`, 724 lines; on `main` they are `src/kfile.inc`; not line by line, see above). (b) the rest of `qdot.s` (3,275 in all) | (a) T-KFILE, with Q8_0 rows since this milestone: NumPy, a batch against single products, and the bits of the x86 engine. (b) the same on rows the port has localized | (a) **Done 2026-12-24**, under emulation. (b) Open: it needs `model_localize` (A6), which writes those forms |
| A5 | The tokenizer; `tokenize` | `tok.s` (875); `unitab.inc` is used as it is in `src/` (data only) | T-TOKFILE, a check on a vocabulary the test writes, against a tokenizer in Python and the ids of the x86 engine; the three tokenizer files of T-GGUF. T-TOK (llama.cpp, the model's vocabulary) needs the model | **Done 2026-12-24**, under emulation; T-TOK not run |
| A6 | The forward pass | `model.s` (6,080) | T-FWD1, T-FWD5, T-FWD5F, T-FWD5B, T-BATCH; the 107 files of T-GGUF that are read with `fwd` (2 for shapes, 105 for the metadata: `model_init` then needs `hp_check` of `src/zhparam.s`) | Open |
| A7 | Generation, drafts, two requests at a time | `gen.s` (3,183), `fiber.s` (241) | T-SPEC | Open |
| A8 | JSON, chat, the server | `json.s` (855), `chat.s` (3,449), `http.s` (819), `main.s` (1,658; its entry is in A1) | T-CHAT, T-SRV, T-AGAIN | Open |

From A6 on the checks need the model and a machine that holds it (T-TOK, the tokenizer
against llama.cpp, needs it already). The
development server holds it and can run an AArch64 binary under `qemu-aarch64-static`,
slowly: enough for the few tokens of T-FWD* against llama.cpp's dumps, which is how the
forward pass can be tied to the reference before an ARM machine with the memory exists.

Choices that are open and belong to their milestones: how many threads and how they are
pinned (A3; the machine above has two cores and one node, so one group of threads); what
`model_localize` copies (A6; with 11.6 GiB the expert stacks stay in the file, as on
the laptop, and then need kernels for the file's form as `src/kfile.inc` has for x86); the
timers (`rdtsc` has no counterpart in user mode that counts cycles; `cntvct_el0` counts
time).

## What has been checked

2026-12-24, in a cloud container on x86-64, the binary run by `qemu-aarch64-static` 8.2.2,
assembled by GNU as 2.42:

- T-GGUF, the 24 of its 29 files that are read with `list`: each stopped with its message
  and exit status 1, the valid one listed. The other five need `tokenize` and `fwd`
  (three of them run since A5).
- T-LIST on two files written by the test (`tests/list_check.py`): ten tensors of every
  element type a file may hold, metadata of every value type with arrays, the first file
  with `general.alignment` 64 and the second without, both with headers that end where
  the two alignments give different offsets. The table is what gguf-py reads; the x86
  engine prints the same.
- They fail when a fault is put into `a64/gguf.s`: without the test for a key length
  that wraps, T-GGUF fails one file; without the step to the next aligned offset, T-LIST
  and T-GGUF fail; with `general.alignment` not stored, or not set back to 32 for the
  next file, T-LIST fails.

Milestone A2, the same day and place:

- T-DEQUANT on a file written by the test (`tests/dequant_file_check.py`): a tensor of
  each of the eight element types, 2,304 values of random blocks with any finite scale
  (zero, negative and subnormal among them). `dequant` writes the bits gguf-py's
  dequantizer gives, for the whole tensor and for a part; the x86 engine too.
- T-EXP (`tests/exp_check.py`): the 18,001 values of `test-exp` are within 7.4e-8 of
  NumPy's exponential (the limit is 1.5e-7), and they are the bits the x86 engine
  writes.
- They fail when a fault is put into `a64/`: the upper two bits of Q6_K from the wrong
  place and the upper nibble of IQ4_NL shifted by 3 (T-DEQUANT, half of the values);
  `expf` rounding its exponent down (T-EXP, the bound and the bits).

Milestone A3 (a), the same day and place:

- T-MATH (`tests/math_check.py`): `test-math` on three files: 805 values between -30 and
  30; 85 values up to 1e-3, where the eps of the norm decides its scale; 85 values up to
  +-100, beyond the bounds `expf` and `vexp8` hold their argument to. The thirteen
  results (sigmoid, SiLU, softplus, sine and cosine, their vector forms with the tails,
  `swiglu`, `vec_mul`, `vec_scale`, the RMS norm without and with weights and four at a
  time, rounding to half precision) are within their bounds of NumPy, 1.5e-7 at worst,
  and they are the bits the x86 engine writes, 13,549 values.
- It fails on faults put into `a64/`: the upper half of `vexp8` taking the remainder of
  the lower, `softplusf` not raising its exponent, the norm leaving out a quarter of the
  squares. While it was written it failed on a real one: the loads of `rms_norm` went
  into a register that held one of its sums.

After a review of A2 (2026-12-24): `expf` and `vexp8` took the bounds of their argument
with `fminnm` / `fmaxnm` and gave another number than x86 for a signaling NaN. With the
comparison and selection they have now, both builds were given 92,312 arguments (every
kind of NaN, infinities, subnormals, random bit patterns, the neighbours of every
rounding tie, values between -100 and 100) through a driver outside the repository: no
value differs. No saved check holds NaN arguments; T-EXP and T-MATH take arguments that
are numbers.

After a review of A3 (a) (2026-12-24): T-MATH had only its first file, in which no
result depends on the eps of the norm or on the bounds of `vexp8`; the port passed
without either. The two other files are for that, and it fails without either now.
`sincos` of an angle past 1.4e19 (2^63 quarter turns; the engine's angles are far below)
differed, because the conversion to an integer overflows to the smallest one on x86 and
to the largest here: the port turns the largest into the smallest. Forty such angles
through `test-math`: the same bits in both builds. What the review could not tell apart
by any value: the terms of the series that lie below single precision (the first
coefficient of the logarithm, of the sine and of the cosine, the low part of pi/2); for
those the evidence is that the lines read the same.

Milestone A3 (b), the same day and place:

- T-LINEAR on a file written by the test (`tests/linear_check.py`): matrices of the three
  float types (rows whose length is no multiple of 16, a matrix of 4,096 rows for many
  chunks, a stack of three) and of the five quantized types. Every product of
  `test-linear` and `test-linear-at`, of a whole matrix and of a part, with 1 to 4
  threads and with 1 and 3 activations, is within 1e-5 of NumPy's on the weights as
  gguf-py dequantizes them; a batch equals single products bit for bit; and for the
  float types the port writes the bits of the x86 engine, with any number of threads.
  264 products. (The x86 engine multiplies the quantized types with a quantized
  activation, other arithmetic; the port will when it has the integer kernels.)
- The pool: the same product 360 times with 1 to 64 threads, each time 41 row jobs over
  2,000 rows: no run hung and every output was the same.
- T-LINEAR fails on faults put into `a64/`: the dot product leaving out a quarter of its
  sums; the second half of the threads ending where the first does.
- `pool_run`, `pool_pair` and `part_range`, which no command of the engine calls yet,
  were not checked then (T-POOL checks them now, see below). **Not checked:** the pool
  where it matters: the emulator runs on an x86 processor and keeps that
  processor's order of stores, so it cannot show a missing `ldar` or `stlr`. Only an ARM
  processor can, and a race there shows rarely.
- A whole matrix is not split between the two halves of the threads by these commands
  (its split is `model_localize`'s, which they do not run, in `src/` neither): all its
  rows are the second half's, and the first half takes them over. Both halves at work on
  their own rows is what the products of a part of a matrix check.

After a review of A3 (b) (2026-12-24), which read the pool against Arm's model of the
order of accesses and found no fault in it or in the products:

- A thread without a processor of its own number stayed on processor 0, the main
  thread's, which a worker starts with; four threads on the two cores of the machine
  above would have been three on one core. Such a thread may now run on any.
- T-LINEAR passes when no worker computes anything (the main thread does every row), and
  with two threads a worker took part in few of its products. **T-POOL** is for the pool:
  `q4asm-a64 test-pool` (`a64/pooltest.s`, a command `src/` has not) runs 300 row jobs,
  200 jobs of every thread, `pool_pair` and `part_range`, and stops when a row was not
  computed exactly once, a thread did not run a job exactly once, a call was lost or two
  shares do not follow one another; `tests/pool_check.py` runs it with 1 to 64 threads
  and asks that the work was shared (the pool counts the chunks of every thread). It
  fails when workers take no part, when a chunk is claimed by a plain store (no end:
  rows are computed twice), when a worker runs a job twice. On an ARM processor it is
  the check of the pool's order of accesses, as far as running it can be one.
- On an AArch64 machine T-LINEAR had nothing in place of the x86 engine's bits. The
  weights of the test are made without a random-number library now, and the checksum of
  the float types' outputs is recorded like those of T-EXP and T-MATH.
- **No saved check** runs a product of several segments (the experts' products have many;
  `src/` has no command for one either): the rows before a segment, the split of later
  segments, their pairs. The review ran 2,000 such products of the port in a harness of
  its own, with up to 40 segments of three tensors and 1 to 7 threads: every row had the
  bits of the port's own dot product. The forward pass (A6) will be their check.
- In both builds a row of F16 values whose length is no multiple of 8, or of BF16 values
  no multiple of 4, loses its last values in a product (the dequantizer converts whole
  groups). The model has no such row.

Milestone A3 (c), the same day and place:

- T-LORA (`tests/lora_check.py`, the test of the x86 engine, now for any number of
  binaries): adapters of F16, F32 and BF16 values and of ranks from 1 to 32 on a matrix,
  two scaled adapters on one matrix, a zero scale, the three matrices of a stack with a
  part of their rows, rows of the two lookup tables, the two convolution weights, and
  five adapters that must be refused. Every result of the port is NumPy's within the
  test's bound, and it is the result of the x86 engine bit for bit (the base matrices of
  the test are F32, which both builds multiply through the float kernel).
- Products of 2, 3 and 5 activations with two adapters on the matrix, and of 3 with one
  on a part of a stack: added to the test after an independent review showed that it
  ran no product of several activations, so that a fault in the projection of any
  activation but the first passed it. Each is NumPy's result and, bit for bit, the
  single products.
- It fails on faults put into `a64/lora.s`: two sums of the F16 dot product added in the
  other order (seen by the test's comparisons of bits, with NumPy it is within the
  bound), every matrix of a stack projected with the first one's A, alpha / rank not
  applied, every activation projected into the buffer of the first (seen only since the
  products of several activations are in the test).
- The review ran both builds on about 15,000 adapters and command lines it generated
  (valid and invalid files, scale texts, 1 to 16 threads, 1 to 5 activations): the same
  status, messages and bits, except the sign of a NaN (see above).
- Nine command lines with `--lora` and `--lora-scaled` that are incomplete, not numbers,
  not finite, or one adapter too many: the status of the x86 engine, and for the last
  its message; the others end with the usage text, which is the port's own.
- On an AArch64 machine T-LORA runs against NumPy only: its matrices come from NumPy's
  random numbers, so no checksum of the x86 engine's output is recorded for it. There a
  fused multiply-add outside the dot product would pass it (the review put one into
  `lora_after`: it fails beside the x86 engine and passes alone).

Milestone A4 (a), the same day and place:

- T-KFILE (`tests/kfile_check.py`, now for any number of binaries and with Q8_0 rows):
  for each of Q4_K, Q5_K, Q6_K and Q8_0 a matrix, a matrix of 8,192 rows that is handed
  out in chunks and a stack of three, of blocks whose every byte is random; whole and in
  part, with 1, 2 and 4 threads and with 1 to 40 activations (Q8_0: 1, 2 and 5, as
  single products, since it has no kernel for several). Every product of the port is
  NumPy's on the weights as gguf-py dequantizes them and the activation quantized as
  the kernels define it, within 2e-5 of the sum of the magnitudes; a batch is the single
  products bit for bit; and every product has the bits of the x86 engine, with every
  thread count. 402 products a binary. The blocks are made without a random-number
  library, and the checksum of the x86 engine's outputs is recorded for an AArch64
  machine, as for T-LINEAR.
- It fails on faults put into `a64/`: a fifth bit of Q5_K read from the wrong byte, the
  offset term of Q6_K times 16, the min term added, the sums of every activation read
  from the first block, half of a Q8_0 block left out, the scale of an activation taken
  from 8 of 256 values, the activations after the 32nd dropped, and (since the review
  below) the sign of a block scale dropped, the float kernel for several activations
  never picked, the delta of an adapter left out after a kernel for several activations. A changed order of the
  last additions of a row is within the bound against NumPy; the comparison with the
  x86 engine's bits or their checksum sees it.
- `act_q8` and `act_q8k` of both builds, cut out of their files into two small programs
  (not a saved check): 1,200 inputs of 2,048 floats, among them blocks of zeros, NaN,
  infinities, random bit patterns, ties and subnormal numbers. The quantized values,
  scales and sums are the same bytes in both. The saved checks reach these routines
  only through the activations of `test-linear`, which have none of those values.
- T-LINEAR no longer multiplies quantized rows through the port's float kernel (they
  have integer kernels now, in both builds). It keeps the types that have none, F32,
  F16, BF16 and IQ4_NL, with rows of a multiple of 256 added (those of the three float
  types go through the float kernel for several activations); for every binary, with
  the bits of the x86 engine. Its checksum was recorded anew.
- An independent review of this milestone found no fault in the assembly. It called the
  routines of both builds from small programs of its own, with blocks, activations and
  products the commands cannot make: every weight position of the K types by one-hot
  activations, about 2,900 random and extreme blocks (any finite f16 scale, all bytes
  0xff, sums at their bounds), 7,680 inputs of the two quantizers, 540 products of 1 to
  3 segments with 1 to 70 activations, 1,188 products with adapters on float and
  quantized matrices, 1,080 of the float kernel for several activations with rows up to
  8,192. The bits were the same in both builds everywhere except the Q8_0 case above
  and the sign of a NaN after an overflow. None of that is a saved check.
- What the review found in the saved checks, and what was done:
  - T-LINEAR did not see whether the float kernel for several activations ran at all.
    It now asks for the note of `test-linear` exactly where the rows have no such
    kernel, and runs 33 activations on the rows of a multiple of 256. 188 products a
    binary.
  - The scales of T-KFILE's blocks were all positive: dropping the sign of a block
    scale passed. They have either sign now (llama.cpp writes negative ones), and one
    in sixteen is zero.
  - No saved check sent the adapters' delta through the path for several activations
    (T-LORA's rows have 64 elements). T-LORA now has a matrix of rows of 256 with two
    adapters and 2, 3 and 40 activations.
  - A kernel called with 33 activations instead of 32 passed: its 33rd sum lands in a
    part of the row job's frame that only a product of several segments reads. The
    limit and the size of the kernels' frame are one constant now (`KM_PAIRS`).
- **Not in a saved check:** the paths of `act_q8` and `act_q8k` for a block of zeros, a
  NaN and an infinity, saturation and the order of the maximum (faults there pass
  `make check-a64`; a saved check needs a command that reads an activation from a file,
  in both builds); a product of several segments (as before); rows of more than 1,024
  elements; a Q8_0 product for a block quantized to -128, where the builds differ.

Milestone A5, the same day and place (the check as it stands after the reviews below):

- T-TOKFILE (`tests/tokfile_check.py`, new, for both builds; `make check-tokfile` runs
  it for the x86 engine in `make check`). It writes a file that holds only a tokenizer:
  the bytes in the byte-to-character encoding of the model's vocabulary, in a shuffled
  order and without three of them (0, which no argument can hold, `~` and 0xFE); the
  tokens of 400 merges it learns from a fixed text, without every seventh; whole words;
  the contractions in either case; runs of digits, which are never a piece; a repeated
  token; tokens of characters the encoding does not use, and with a sequence of it cut
  short; a token longer than the symbol table; characters of two, three and four bytes
  of every class that has them (no whitespace has four bytes) with a blank, a letter or
  `#` beside them as tokens; a merge list with a line that is no merge and a merge
  listed twice. 800 token strings, 452 lines of merges.
- Keys in it share a slot of the engine's hash tables. Two that are both there: tokens
  of equal length, and a token stored before its own beginning; merges with other left
  bytes, with other right bytes, with a longer right part and with a longer left part
  (the last two laid out so that a lookup that does not compare the lengths takes the
  rank of the wrong merge and gives other tokens). And one that is not there, in the
  slot of one that is, of its length and with its first and last byte: a word, a left
  part and a right part of a merge. A lookup that compares none of the bytes, or only
  the first, the last or both, finds it; one that compares any byte in which the two
  differ does not. One word that is not there differs from a token only in its first
  byte: such keys never have the same slot. The token stands in its own slot, which is
  the one after the slot of the word, and another token holds the slot of the word, so
  the lookup of the word goes on to it. No token is moved from its slot for this.
- 81 texts: contractions before a blank and between letters, white space, code,
  numbers, CJK, emoji, combining marks, characters of two, three and four bytes that
  end the text, long pieces without a break, six pieces longer than the 65,536 symbols
  of the merge table (two cut inside a character, one whose rest after the cut is a
  token, one that is a token itself), the keys above, and five of bytes that are no
  UTF-8.
- The 76 texts that are UTF-8 are also tokenized by a tokenizer in Python that is
  written from the expression of the pre-tokenizer and the definition of byte-level BPE,
  not from the engine's code; both builds give its ids. Pieces up to 1,500 bytes are
  merged by the definition as it stands, longer ones by the same rule with a heap, and
  the test compares the two on every short piece. Two rules in it are the engine's
  own: a piece that is a token is taken whole, and a piece of more than 65,536 bytes is
  merged in parts of that length. The five texts that are no UTF-8 have no such
  reference: they are compared between the builds, and through the checksum.
- The character classes are those of `src/unitab.inc`. For the characters of the texts
  their letter, mark and number bits agree with the Unicode database of Python
  (characters of category C above ASCII are left out), and above ASCII their whitespace
  bit with `str.isspace`.
- The checksum of the x86 engine's output is recorded for an AArch64 machine, and
  `make check-tokfile` asks the x86 engine for it too, so the five texts without a
  reference are held to something there as well.
- T-GGUF's three tokenizer files (too many tokens, tokens past the byte pool, too many
  merges) now run for the port: 27 of 29, each with its message and status 1. The other
  two need `fwd`.
- An independent review of this milestone found no difference between the port and the
  x86 engine: `a64/tok.s` read against `src/tok.s` branch by branch, and about 65,700
  runs of both (random bytes, every lead byte with 0 to 4 continuation bytes, overlong
  forms, the borders of all class ranges, vocabularies of up to 524,288 tokens and
  merges, pieces around and beyond 65,536 bytes, damaged files), the same output,
  message and status everywhere. None of that is a saved check. Two things it noted
  are the same in both builds: an empty array of tokens or of merges stops with "out of
  memory"; and a sequence of the right form is one character also where UTF-8 does not
  allow it (overlong forms, surrogates, values above U+10FFFF, a first byte above F7),
  which the comment above `cls_at` now says in both sources.
- What that review found in T-TOKFILE, and what was done. Each of these faults in
  `a64/tok.s` passed the check as it was committed first, and fails it now:
  - the contractions left out, one of them dropped, or their case not folded: every
    contraction stood before a blank or the end, where the next alternative gives the
    same piece. They stand between letters now, and each is a token;
  - a run of digits taken as one piece: no token or merge spanned two digits;
  - a lookup of a token or of a merge that gives up, or compares no lengths, where the
    entries differ in length, and a merge lookup that gives up at other right bytes: the
    keys that shared a slot differed in one way only;
  - the cut of an over-long piece one symbol early, and its rest started as a new
    piece (which the first version of this page called no change): the long texts had
    no merge at the cut;
  - a continuation byte read as a first byte; the first byte of four giving more or
    fewer bits; a sequence of the encoding read past the end of a vocabulary string, or
    without a look at its second byte; a mark not ending a run of other characters.
  `make check-tokfile` gave ten of the then 42 texts no reference (one binary, no
  checksum); five have none now, and the checksum is asked for.
- A second review, of those changes, confirmed their counts and the heap version of the
  merge rule (no difference from the definition on 4,000 random rank tables), and put
  more faults into `a64/tok.s`. These passed, and fail now:
  - a character that ends with the last byte of the text taken as cut short: no text
    ended in a character that decided its piece;
  - a lookup that compares none of the left or of the right bytes of a merge, or only
    the first byte of a key: the keys that shared a slot were all in the table;
  - a number of several bytes taken as one byte; only one CR / LF taken after a run of
    other characters; a contraction made of `'le`;
  - a sequence of two bytes that the encoding does not use read as one of it, the last
    token and the last merge of the file not stored (the tokens and the merge that
    would show it stood in no text); the look for a whole token after the cut of an
    over-long piece instead of before it;
  - sequences that UTF-8 does not allow refused: an overlong form, a surrogate, a
    value above U+10FFFF (each is a token with a letter after it now), and an overlong
    form of an ASCII letter given the class of that letter.
- A third review, of those changes, confirmed their counts again and found one
  statement of this page false: the two parts of merges that are not there did not
  have the last byte of the ones that are, so a lookup that compares only the last
  byte of a part, or the first and the last, passed. They have it now (a byte added to
  both keys of a slot leaves them in one slot). Further faults of its own that passed,
  and fail now: at most two or three CR / LF, or no CR, taken after a run of other
  characters; a number of four bytes taken as shorter; `'vr` and `'ld` as
  contractions; a sequence of three bytes in a vocabulary string read as one of the
  encoding; a first byte C0 or F5, a low surrogate, and an overlong form of
  three or four bytes of an ASCII letter, each read otherwise than the x86 engine
  reads it; a lookup of a token that leaves out the first byte.
- A fourth review, of those changes, confirmed the counts of this page against the
  test and found no fault in the engine and nothing broken. It found four statements
  of this page inexact, which are corrected here without a change to the check: the
  arrangement for the first byte of a token was described as a token moved from its
  slot; the number of tokens in a row for the last byte was given as 434; the count of
  runs that do not finish was given as fixed; and one fault that changes nothing was
  counted among those that cannot be reached. It also named three narrower faults that
  pass, which "Not checked" lists now.
- Faults put into `a64/tok.s`, the port run alone with the checksum: 217, the lists of
  the author and of the second and third review together (a few are in more than
  one). 169 fail the check: 143 against the tokenizer in Python alone, 20 through the
  checksum only (all in how bytes that are no UTF-8 and vocabulary strings cut short
  are read), and 6 did not finish in the 60 s given to a run here (stopped; the check
  itself stops a text after 120 s). How many do not finish depends on the load of the
  machine: in the run of the fourth review one of the six finished and failed against
  the tokenizer in Python, 144, 20 and 5 there. 48 pass:
  - 26 change nothing that can be written, by a reading of the code: masks and limits
    that keep the same bits or the same sequences; a letter or a mark counted among the
    characters that may not stand before a word (the next test takes it); a blank at
    the end of the text tested as a character; marks of unchanged symbols left set; the
    vector parts of the merge pass and of the search for the lowest rank taking a block
    more or fewer; the rank of the last symbol read (it is merged with nothing); a
    piece of exactly 65,536 bytes cut; the rank of a merge counted without the line
    that is none (the order stays); the hash without its last byte or without the
    value between its halves (the same for storing and for looking up); a length
    compared in 32 bits; a repeated token stored without a look for the first, or over
    it; a line without a blank stored as a merge with an empty right part, and a line
    split at its last blank (the encoding leaves no blank inside a part); the
    character of the encoding for byte 0 stored without the subtraction of 256 (the
    byte that is written is 0 all the same).
  - 5 cannot be reached through `tokenize`: the three checks of the end of the text (a
    zero byte follows the argument) and the two checks of the room for ids (no argument
    is long enough to fill it).
  - 1 is caught by T-GGUF, not here: the bound of the byte pool for tokens left out.
  - 16 are faults no saved check sees. 13 are lookups that compare only some of the
    bytes of a key: the last byte of a token left out; the first two bytes, the first
    half or every other byte of a token compared; the first or the last byte of a part
    of a merge left out, its first two bytes or every other byte compared; the sum of
    the lengths of the two parts compared instead of each. Three are bounds: the limits
    of 524,288 tokens and of as many merges taken one too low, and the bound of the
    byte pool for merges left out. See "Not checked".
- **Not checked:** T-TOK, the tokenizer against llama.cpp on the vocabulary of the model
  (it needs the model and a llama.cpp tree); a vocabulary of the model's size, or of
  exactly the 524,288 tokens and merges the tables hold (the first review ran that in
  both builds; a limit taken one too low passes every saved check); merges past the
  byte pool (T-GGUF has a file for tokens past it, none for merges); a text that fills
  the 1,048,576 ids of `tokenize`; a text that ends inside a sequence or inside a
  contraction with no zero byte after it (the argument of `tokenize` always has one, so
  the three checks of the end of the text in `cls_at` and `pretok_len` change nothing
  there; the texts of the server have none); most lookups that compare only some of
  the bytes of a key. Such a lookup passes whenever it still compares one byte in which
  the key that is there and the one that is not differ, and the keys of the test
  differ in several. Two keys of one length that differ in one byte never have the
  same slot, so a lookup that leaves out one byte shows only where the search for a
  key that is not there goes on, past other keys, to the slot of a key that differs
  from it in that byte. The test arranges that for the first byte of a token, with
  keys of five bytes: a lookup that leaves out the first byte only of keys of
  six bytes or more passes. For the last byte it would take 435 tokens in a row, and
  for the parts of a merge it is not arranged. Three more faults of the fourth review
  pass, each narrower than one that fails: the first bytes F6 and F7 refused (the test
  has F5 alone), values from 0x180000 refused (from 0x140000 fails), and at most five
  CR / LF taken after a run of other characters (at most four fails).

Since the merge into `main` (2026-12-24, [D89](decisions.md#d89)), on the laptop
([machines/laptop.md](machines/laptop.md)), the binary run by `qemu-aarch64-static`
11.1.4, assembled by GNU as 2.47:

- The port was written beside an x86 engine whose kernels for K rows in the file's form
  were `src/qdotf.s`. `main` has others for the same rows, `src/kfile.inc`, assembled
  for AVX, AVX2 and AVX-VNNI, and the file of the branch is not on `main`. T-KFILE now
  runs the x86 engine with the weights in the file's form (`Q4ASM_MEM=file`: the stacks
  stay in the mapped file, the K matrices are copied as they are) and each of the three, and for the
  Q8_0 rows also as it is: 1,257 products of the x86 engine and 402 of the port. A
  product of K rows has the same bits in its four runs (the three levels and the port),
  one of unplaced Q8_0 rows in its two, and the checksum recorded on the branch
  (`A64_KFILE_BITS`) is unchanged. So the port's integer kernels write what four other
  implementations of them write.
- Where the x86 engine places Q8_0 rows as a model run does, it has a kernel for several
  activations for the large matrix and sums in another order than `kern_q8`: those
  products are compared with NumPy, with single products and among the levels, not with
  the port.
- `make check-a64` as a whole, with the x86 engine of `main` beside the port: passes.
  The branch's own tree passes it on the same machine with the same tools.

2026-12-25 ([D90](decisions.md#d90)), on the laptop with the same tools. Three changes of
`src/` were carried over; the records above are of the port before them:

- `a64/gguf.s`: a tensor with a dimension of 0 stops the program with a message. Before,
  both builds read such a file.
- `a64/io.s`, `a64/util.s`: standard output is written whole, or the run ends with
  `q4asm: cannot write to standard output` and exit status 1. A short write is continued
  and an interrupted one made again. The exception `src/` makes for the command `serve`
  is not here; the port has no server.
- `a64/tok.s`: a piece of more than 65,536 bytes is merged as one, not in parts, so the
  second of the two rules named under A5 is gone from the engine and from the tokenizer
  in Python. A vocabulary without a token for one of the 256 bytes is refused. An empty
  array of tokens or of merges stops with a message of its own, no longer with "out of
  memory".
- Not carried over: the reading of the options (above), and the comparison of the
  metadata with the engine's numbers, which belongs to `model_init` (A6).

`make check-a64` as a whole passes with these changes, beside the x86 engine:

- T-GGUF: 41 of its 148 files, the 35 that are read with `list` and the 6 with
  `tokenize`. The other 107 need `fwd`.
- T-TOKFILE: 86 texts, 81 of them with the tokenizer in Python as reference, the same ids
  in both builds; three vocabularies without a byte refused by both. Its vocabulary has
  all 256 bytes now and there are five more texts, so the recorded checksum
  (`A64_TOKFILE_BITS`) is new. The four other checksums are unchanged.
- T-LIST, T-DEQUANT, T-EXP, T-MATH, T-LINEAR (376 products), T-KFILE (1,659), T-POOL and
  T-LORA pass as before.
- T-IO, new: 25 of 25 cases.

Not checked: the binary on a processor. Everything above ran in an emulator.
