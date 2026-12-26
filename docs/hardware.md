# The machine q4asm is written for

q4asm is written for one server, and most of its design follows from what that server can
and cannot do. This page describes the processor, what was taken into account for each of
its properties, and, at the end, what the program finds and chooses when it starts on
another machine.

The measurements quoted here are recorded, with their dates and conditions, in
[decisions.md](decisions.md) (D8, D9, D12, D20, D21, D22, D24) and [plan.md](plan.md); those
files own the numbers. The complete record of the machine itself (what the system
reports, its settings, and every constant that was tuned on it) is
[machines/dl360p.md](machines/dl360p.md).

![The processor as the engine sees it](img/cache.svg)

## The target

| | |
|---|---|
| Processors | 2 x Intel Xeon E5-2697 v2 (Ivy Bridge-EP, 2013), 2.7 GHz |
| Cores | 12 per socket, 24 in total; two hardware threads per core (48 logical processors) |
| Vector instructions | AVX (256-bit floating point), F16C, SSE4.2 and older. No AVX2, no FMA, no AVX-512 |
| Caches | 32 KB L1 data and 256 KB L2 per core; 30 MB L3 per socket, shared and inclusive |
| Memory | 2 NUMA nodes of 64 GB; 4 channels of DDR3-1600 per socket, all eight populated |
| System | Linux x86-64 |

The model, for scale: the weights that one pass reads are 2.9 GB, a hundred times the L3
cache of a socket. The private copy of the weights, every matrix but the two lookup
tables, is 22.7 GiB: 20.4 GiB of expert stacks and 2.3 GiB of everything else
([machines/laptop.md](machines/laptop.md#what-the-program-finds-and-takes) has the
parts).

## What follows from the instruction set

**Floating point is 8 wide, integers are 16 bytes wide.** AVX has 256-bit registers for
floats only; 256-bit integer instructions came with AVX2. So norms, activations and the
attention arithmetic use `ymm` registers, and every integer kernel works in `xmm` registers
with the VEX-encoded SSSE3 and SSE4.1 instructions: `vpmaddubsw` and `vpmaddwd` for the
products, `vpshufb` and `vpmovsxbw` to unpack scales, `vpsadbw` for sums. This is rule
[R2](standards.md#r2) of the project.

**The multiply of the Q8_0 kernel is built around `vpmaddubsw`.** That instruction
multiplies unsigned bytes by signed bytes. Weights and activations are both signed, so the
kernel moves the sign of the weight onto the activation (`vpsignb`) and takes the absolute
value of the weight (`vpabsb`); the products are the same and fit the instruction. Eight
blocks of 32 values are summed in integers, then scaled together in floating point.

**One port multiplies, and a step is as long as its end.** Every vector multiply, integer
or float, goes to one port, one a cycle; adds, sign, absolute value and shuffles of
integers have two other ports. The Q8_0 kernel does 34 multiplies for 256 weights, which
would be 4.3 cycles per block of 32; with the weights in a cache it needs about 6. No
port holds it there: the same instructions with inputs that are ready run at the
multiplier's rate. A step of 256 weights is as long as the results of its last multiply
take to reach the float sum of the row, and what shortens that end shortens the step
([D68](decisions.md#d68)); for rows that are in a cache the float part of a step is
therefore computed in the middle of the next step, and nothing is prefetched
([D69](decisions.md#d69)). What then bounds such a step is the number of its
instructions, a little over two a cycle, so those rows are multiplied with two
activations a pass, which share what depends on the weights alone
([D71](decisions.md#d71) to [D75](decisions.md#d75)). The kernels of the K formats, with a block of weights
unpacked once for all activations, are bound by the multiplier itself, so there the
count of multiplies was cut: five for 64 weights where there were six
([D70](decisions.md#d70)). A float kernel would do no better: 8 products per multiply
and add instead of 16 per two multiplies. When the weights come from memory this does
not show, because the thread waits for memory most of the time; the kernel uses that for
a batch and multiplies each piece of a row with up to four activations while it is there
([D24](decisions.md#d24)).

**A 256-bit load takes a cycle.** The two load ports carry 16 bytes each, so the
processor loads 32 bytes a cycle, as one `ymm` or two `xmm`. A float sum that takes one
operand of every product from memory and loads the other as well (a row times a vector)
does two loads a product and runs at half of what the multiplier allows; it comes close
to the multiplier only where several products share a load: one activation with two
rows, one piece of a key with four heads, the values of a cell with two heads
([D59](decisions.md#d59), [D66](decisions.md#d66), [D67](decisions.md#d67)). The
integer kernels load 16 bytes a product and are bound by the multiplier first.

**No fused multiply-add.** Sums are a multiply followed by an add, in a fixed order. That
order is part of the result: batches, speculative decoding and the single-token path give
the same logits bit for bit only because every path adds in the same order
(test T-BATCH in [testing.md](testing.md)).

**No gather instruction.** Table rows (embeddings, the n-gram hash table) are fetched with
ordinary address arithmetic. The exponential function is a vector polynomial of its own
(`vexp8` in `math2.s`), used by softmax, sigmoid and SiLU, eight values at a time.

**F16C is the one modern extension the processor has, and it is used a lot.** The block
scales of Q8_0 weights are half floats (`vcvtph2ps`, eight scales per instruction), and the
attention keys and values are kept as half floats, which halves what full attention reads
from its cache on a long context.

## What follows from the memory bus

This is the property that decides the speed. A program that only reads memory
(`tools/membw.c`), with 24 threads placed as the engine places them, gets 91.5 GB/s from
the eight memory channels.
One pass reads 2.9 GB, so 31 passes per second is the bound for any lossless engine on this
machine, whatever its arithmetic costs. q4asm runs a pass in about 47 ms, which is 21 passes
per second.

The arithmetic is not what separates the two numbers: with the multiply instructions of the
Q8_0 kernel replaced by plain loads, a large product runs at the same 84 GB/s as before
(measured 2026-12-08). That holds for the first activation of a product. A second token in
the same pass is arithmetic the wait for memory can hide only if it is done in the same
pass over the weights. The design rules that follow from it:

- **Read every weight once, in the form it is stored in.** The kernels multiply the
  quantized rows directly with a quantized activation (integer arithmetic, as llama.cpp
  does). A dequantized copy of the weights would be four times the bytes.
- **Make the stream simple.** At start the weights are copied into private memory. Q8_0
  rows are rearranged on the way: all block scales of a row first, then all values, so the
  values are one unbroken stream and the scales convert eight at a time. The values of
  every four blocks are interleaved, four of each in turn, and the quantized activation
  comes in the same order: a vector of 16 values then holds four of each block, the
  multiplies leave one sum per block, and the sums of eight blocks need six plain adds
  and no horizontal ones ([D68](decisions.md#d68)). K blocks keep their format, with
  the weights of every two sub-blocks interleaved the same way, so that one multiply
  applies the scales of both ([D70](decisions.md#d70)). The copy is lossless.
- **Get more tokens out of one read.** A batch of several positions reads the weights once.
  Speculative decoding turns that into speed: see
  [architecture.md](architecture.md#speculative-decoding). In a prompt, batches of 128
  tokens read a third fewer bytes than batches of 64, but take about as long: there the
  kernels are bound by the processor's integer units, not by the bus
  ([D48](decisions.md#d48)).
- **Do not read what will only be overwritten.** The 2 MB state of a linear-attention
  block is written new with every token. Written the usual way, the processor first reads
  every line it is about to replace; it is written past the caches (`vmovntps`) instead.
  For a batch that alone would not do, because the next token of the batch reads what
  the token before it wrote. So the rule is applied row by row: a row of 512 bytes goes
  through all tokens of the batch while it is in L1, and the state of a block is read
  from memory once per pass, however many tokens the pass has.
- **Do not let the bus wait.** Between two products the main thread works alone and the
  bus is idle. Threads without work ask for the weights of the next product in that time
  (`prefetcht1`), each for the slice it will read. Work the next product does not need is
  done while it runs instead ([D44](decisions.md#d44)).

## What follows from two sockets

Each socket has its own memory channels. Memory of one socket read from the other is
slower and uses the other socket's channels, so:

- Every matrix is split in two: the first half of its rows lives in the memory of socket 0,
  the second half in the memory of socket 1 (for matrices below 4 MB, 56% and 44%: the
  threads of socket 1 start every small product a few microseconds behind, because the
  activation and the lines the results go to live on socket 0). The copy at start is made by the threads that
  will later read the rows, which is what places the pages.
- A product over part of a matrix splits that part in half between the sockets, but its
  rows lie where the whole matrix put them. The draft head read the first 65,536 rows of
  the output layer, all in socket 0's half, so it has a copy of its own, split like any
  matrix ([D40](decisions.md#d40)): a draft step takes a quarter less time. With 4 bits
  a weight in that copy instead of the file's 6.56 a draft step reads 76 MB instead of 110
  ([D78](decisions.md#d78)); with the 32,768 rows it has since [D86](decisions.md#d86) the whole copy is 38 MB, and
  most steps of `-s gain` read 19.
- Threads are pinned, one per core, 12 on each socket. A product is one job over the rows
  of a matrix; a thread takes rows of its own socket first.
- What has to cross the sockets is kept small: the quantized activation (a few kilobytes,
  prepared once per product by the main thread) and the results.

![How a matrix is placed and read](img/numa.svg)

Large pages (2 MB) were tried for the weights and rejected: the kernel took them from
whichever node had free blocks, all weights landed on one socket and a pass took 70%
longer. The expert matrices are also smaller than 2 MB, and their two halves belong to
different sockets.

## What follows from the caches and the prefetchers

- **The stream prefetcher stops at every 4 KB page.** The kernels therefore ask for the
  weights ahead themselves: 1536 bytes in the Q8_0 kernel, 768 in the K kernels. Worth 2
  to 3% on a matrix that is not in the caches, and 1 to 2% of a pass for the K kernels.
- **The adjacent-line prefetcher couples cache lines in pairs of 128 bytes.** A word that
  one thread writes and a word that another thread reads must not share such a pair, or
  every write pulls the neighbour's line away. Every shared word of the thread pool has a
  pair of its own. Getting this right was worth more than 3% together with the prefetching
  by idle threads.
- **L2 has 512 sets.** Data that lies 1024 bytes apart falls into 32 of them. The value
  slices of the attention cache lie exactly like that, and reading them in place fetched
  every cell eight times; the attention job now gathers its slice of every cell into one
  block first. This is part of the attention rework that made long contexts 14% faster.
- **L1 has 64 sets of 8 lines, and the workspaces of the tokens of a batch are a
  multiple of 4 KB apart.** The same field of eight tokens falls into the same sets. The
  batch job of the delta rule copies the keys, queries and values of a group of tokens
  to its stack first. With groups of seven none of them was 4 KB from the row being updated; the groups of nine
  since [D86](decisions.md#d86) give that up for one group in a pass with eight drafts.
- **Twelve threads on a socket, sixteen heads.** A job with one unit per head of linear
  attention gives four threads two heads and eight threads one, and lasts as long as two.
  The batch job of the delta rule hands out quarters of heads instead
  ([D43](decisions.md#d43)).
- **L3 is shared and inclusive, and its content is replaced in roughly a millisecond** while weights
  stream through it. Nothing the main thread keeps between two products can be assumed to
  be in a cache; the work between products is kept short for that reason.
- **Small products are handed out without a shared counter.** For a matrix below 4 MB each
  thread has a fixed share of the rows and claims it with one compare-and-swap on a word of
  its own. A counter that 24 threads on two sockets update made up nearly half the time of
  a 1 MB product.

## What follows from the cores

- **One thread per core.** The two hardware threads of a core share its caches and its
  memory requests; 48 threads were 13% slower than 24 on a batch of 32 tokens and 41%
  slower on a prompt of 2,700 ([D81](decisions.md#d81)).
- **Threads are raw `clone` threads that spin before they sleep.** A product lasts tens of
  microseconds to a few milliseconds and there are about 490 of them per pass, so workers
  wait for the next one in a `pause` loop and go to sleep (futex) only after a long idle
  time. The server uses no processor time between requests.
- **A thread that the system holds back does not stall a job.** Large products are handed
  out in chunks that any thread of the node may take; for fixed shares the main thread
  takes over the share of a thread that has not started after a short wait.
- **Short work goes to the neighbours, not to everyone.** A job for all threads costs a
  write that 23 cores on two sockets must see and a word of each to read back. The work
  per token between two products is a few thousand cycles; for a token and its drafts it
  is shared with two cores of the same socket only.

## What follows from the disk

A token reads 16 rows of 72 bytes from the n-gram table (10.7 GiB, 160 million rows) and
one row of the token embeddings. A hash of the last three tokens picks the rows, so for
new text nearly every row is new, and the page cache does not keep rows that were read
once: after days of serving, about a fifth of that split file was in it (2.2 of 10.7 as
[D54](decisions.md#d54) counted it). Where the file lies decides what a missing row
costs. On this server it is a ZFS dataset with compressed records of 128 KB: 16 rows
read one after the other took 11 to 15 ms, the same rows again 0.07 ms. Text that nobody
ran before therefore paid up to 8 ms a token in generation and a fifth of the time of a
prompt, on the main thread, between the row jobs, where no timer of a section saw it;
benchmarks that repeat their texts do not show it at all ([D54](decisions.md#d54)).

- **Ask before reading.** `madvise(WILLNEED)` for the 16 rows of a token, then the
  reads: the kernel fetches them side by side. In a batch the tokens' rows are fetched
  on the worker threads.
- **Or keep the tables.** With `-P` both tables are copied into private memory at start
  (11.0 GiB: the n-gram table and 0.27 GiB of token embeddings; 15 to 35 s), and no
  request waits for the disk. The pages of the file that
  the copy pulled into the page cache are given back as it goes (`MADV_PAGEOUT`), or
  they would fill one node and push later allocations to the other.
- **Place first, then take.** Memory that is first written late lands wherever a node
  has room left. A pass of 16 tokens at start writes the state sets, workspaces and
  caches from the threads that use them, before the tables take their share.

## What follows from "no libc"

The program is one static binary (its size is in the [README](../README.md)) that talks
to the kernel through system calls only (`mmap`, `clone`, `futex`, `sched_setaffinity`,
sockets, files). There is no
allocator, no runtime and no start-up code that the project does not own. This was asked for ([D1](decisions.md#d1), [D7](decisions.md#d7)); its practical side is that
every instruction on the path of a token is in `src/`.

## Running it on another machine

Until 2026-12-24 a build was for one machine, and each machine had a branch. Now the
program asks when it starts (`src/zenv.s`, [D87](decisions.md#d87)), and `q4asm env`
prints the answers ([usage.md](usage.md#the-machine)). It needs Linux on x86-64 with AVX
and F16C, or macOS 10.14 through the second build target; without AVX it ends with a
message.

| What it asks | How | What follows |
|---|---|---|
| The instructions | CPUID: AVX2, AVX-512 F, DQ, BW, VL and VNNI (leaf 7), AVX-VNNI (leaf 7, subleaf 1) | The kernels. AVX: those of `src/qdot.s`, written and placed for the server, on private forms of the weights. AVX2: kernels that multiply 32 bytes an instruction, on the weights in the order of the file (`src/kfile.inc`). AVX-VNNI: the same with `vpdpbusd` for the Q8_0 rows, one instruction for multiply and add, on values stored plus 128. AVX-512 with VNNI: 64 bytes an instruction, a K block unpacked into registers (`src/zk_zen4.s`) |
| The cpus the process may use, and for each its core, its kind and its memory node | `sched_getaffinity`; then, on each cpu in turn, CPUID leaf 0xB (the core), leaf 0x1A (an efficiency core) and leaf 4 (a third-level cache: the low-power cores of a Core Ultra have none), and `getcpu` (the node) | The default of `-t`: one thread per core, low-power cores left out. The cpu of every thread: the first half of the threads on the first node, the second half on the others; within a node the performance cores first, then the efficiency cores, the second hardware threads last. On the server that is the order `pin_self` had fixed. On one node with exactly two third-level caches of as many cpus and cores each (AMD, leaf 0x8000001D: a Ryzen of two chiplets) the halves go to the two caches instead ([D93](decisions.md#d93)) |
| The memory | `sysinfo`; in the macOS build the layer asks the system for `hw.memsize` (`os_sysinfo` in `src/macos.s`) | Whether the private copy holds every matrix (memory of 1.5 times the copy or more, and a use for it: the private K forms of the AVX kernels, or a second node), or the expert stacks stay in the mapped file (nine tenths of the bytes; an AVX machine then reads them with AVX kernels for the file's layout). Below the copy plus 4 GiB the experts of a pass are read ahead |

The machines, as the rules above sort them:

| Machine | Kernels | Weights | Threads |
|---|---|---|---|
| The server (2 x Xeon E5-2697 v2, 128 GB, two nodes) | AVX, `qdot.s`: unchanged | every matrix copied and placed by node, 22.7 GiB: unchanged | 24, pinned as before |
| A laptop (Core Ultra 5 225H, 32 GB) | AVX-VNNI | 2.3 GiB copied, the experts (20.4 GiB) in the page cache | 12 of 14 cores (the two low-power cores are left out) |
| MacBook Pro 2019 (Core i5-8279U, 8 GB, macOS) | AVX2 | 2.3 GiB copied, the experts read ahead from the disk | 4, not pinned |
| A shared server (Ryzen 9 7950X, 64 GB) | AVX-512 with VNNI | 2.3 GiB copied, the experts in the page cache | 16, half on each chiplet |

What stays written for the server. The kernels of `qdot.s` and every constant of the
table in [machines/dl360p.md](machines/dl360p.md#constants-chosen-on-this-machine) were
chosen by measurements there, and the code of the server's path was not moved by a byte
when the other paths were added. The kernels for AVX2 and AVX-VNNI are those of the
former branches for the laptop and the MacBook: they have the methods the engine had on
2026-12-10 and not the later ones for a round of drafts and for prompt batches
([D68](decisions.md#d68) to [D76](decisions.md#d76)), which were worked out on the
server's processor and are not carried over. Limits are the server's too: 128 tokens a
batch, 16 checkpoints of the state and 4 kept conversations, which is more memory than a
machine with 8 GB has to give.

| Machine | What it would still gain |
|---|---|
| AVX2 or AVX-VNNI | The methods of D68 to D76 in 256-bit kernels: weights loaded once for two and four activations, the float part of a step moved behind the next. Measured there, not assumed |
| AVX-512 with VNNI | Done since [D92](decisions.md#d92) for the integer kernels (`src/zk_zen4.s`); the float kernel and the vector functions stay with AVX |
| More than two memory nodes | The matrices are split in two parts; nodes after the first share the second |
| Little memory | Fewer checkpoints and kept conversations (`N_CK`, `N_PARK` in `src/gen.s`), which are fixed sizes |
| Faster memory, or more channels | Nothing; this is where the engine gains most |
| Another model | The forward pass in `src/model.s` follows one architecture ([SPEC.md](../SPEC.md)), with its sizes as constants of the source; a file whose metadata states other numbers is refused when it is loaded (`src/zhparam.s`, [D90](decisions.md#d90)). The kernels, the thread pool, the tokenizer and the server are general |
