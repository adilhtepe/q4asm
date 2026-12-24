# The laptop: the record of this branch

This file exists only on the branch `laptop`. The branch is `main` plus what one laptop
needs to run the engine: a table of its cores, a rule for what is copied into memory, a
set of kernels for the weights that are not copied, and a program for its integrated GPU.
Unlike `dl360p`, whose source is the source of `main`, this branch changes the engine.

`main` describes the server the engine was written for ([hardware.md](hardware.md)); what
is said there about the instruction set, the two sockets and the memory bus is about that
server, not about this machine.

What is deliberately not here: network addresses, credentials, account and host names,
and where the model lies on the disk (`local.mk` is not tracked on this branch).

## State

| | |
|---|---|
| Based on | `main` at `d279755` (2026-12-20) |
| Before | `main` at `fa0f1f3` (2026-12-10), four commits `a1de6d9` to `bd6beaa`, not rebased until 2026-12-24 |
| Put on the present base | 2026-12-24, in a cloud container that has neither the model nor the laptop |
| Checked there | the build; T-KFILE, T-GGUF, T-LORA (the three checks that need no model) |
| **Not checked** | **everything that needs the model: `make check` has not been run on this branch.** Until it has passed on the laptop, this branch is a candidate, and the old one is what is known to work there |

## Hardware

As the system reported it on 2026-12-24 (`lscpu`, `/proc/cpuinfo`, `/sys`).

| | |
|---|---|
| Processor | Intel Core Ultra 5 225H (family 6, model 197, stepping 2, microcode 0x122) |
| Cores | 14, one hardware thread each, one memory node |
| Logical processors 0 to 3 | P cores, up to 4.9 GHz |
| Logical processors 4 to 11 | E cores, up to 4.4 GHz |
| Logical processors 12 and 13 | low-power E cores, up to 2.5 GHz; they do not share the L3 cache |
| Lowest clock | 0.4 GHz |
| Memory | 32 GB, of which the system reports 31 GB usable |
| Integrated GPU | Arc 130T (not read on 2026-12-24; from the work of 2026-12-11 to 13) |

Caches. Of processor 0 (a P core), from `/sys/devices/system/cpu/cpu0/cache`: L1 data
48 KB, L1 instruction 64 KB, L2 3,072 KB of its own, L3 18,432 KB shared by processors 0
to 11. Over the machine `lscpu` reports L2 as 22 MB in 7 instances and one L3. How the
22 MB divide among the E cores was not read.

Processor flags (`/proc/cpuinfo`):

    fpu vme de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush dts acpi
    mmx fxsr sse sse2 ss ht tm pbe syscall nx pdpe1gb rdtscp lm constant_tsc art
    arch_perfmon pebs bts rep_good nopl xtopology nonstop_tsc cpuid aperfmperf
    tsc_known_freq pni pclmulqdq dtes64 monitor ds_cpl vmx smx est tm2 ssse3 sdbg fma cx16
    xtpr pdcm pcid sse4_1 sse4_2 x2apic movbe popcnt tsc_deadline_timer aes xsave avx f16c
    rdrand lahf_lm abm 3dnowprefetch cpuid_fault epb ssbd ibrs ibpb stibp ibrs_enhanced
    tpr_shadow flexpriority ept vpid ept_ad fsgsbase tsc_adjust bmi1 avx2 smep bmi2 erms
    invpcid rdseed adx smap clflushopt clwb intel_pt sha_ni xsaveopt xsavec xgetbv1 xsaves
    split_lock_detect user_shstk avx_vnni lass lam wbnoinvd dtherm ida arat pln pts hwp
    hwp_notify hwp_act_window hwp_epp hwp_pkg_req hfi vnmi umip pku ospke waitpkg gfni vaes
    vpclmulqdq rdpid bus_lock_detect movdiri movdir64b fsrm md_clear serialize arch_lbr ibt
    flush_l1d arch_capabilities

What the engine uses of them on this branch: `avx`, `f16c`, `ssse3`, `sse4_1` as on
`main`, and `avx2` in `src/qdotf.s`. What the processor has and the engine does not use:
`fma`, `bmi1`, `bmi2`, `avx_vnni`, `gfni`. It has no `avx512*`.

## System

| | |
|---|---|
| Distribution | Manjaro Linux |
| Kernel | Linux 7.3.9-1-MANJARO x86_64 |
| Transparent huge pages | `always`: the private copy of the weights gets them without the engine asking. On the server they were rejected because of its two memory nodes ([hardware.md](hardware.md)); here there is one node. Not measured |
| Hardware threads | none (`smt/control`: `notsupported`) |
| `perf_event_paranoid` | 2 |

Tools on the machine: GNU assembler and linker 2.47, GNU Make 4.4.1, g++ 16.2.1, Python
3.13.12.

## What differs from `main` in the source

| Where | What | Why |
|---|---|---|
| `src/thread.s`, `pin_cpu` | Thread i runs on logical processor i; the table has 14 entries and `-t` above 14 is refused. With `PIN_E_FIRST` set at assembly the first eight threads run on the E cores | The numbering of the server (12 cores on each of two nodes) does not exist here. Under a long load of all cores the machine held its P cores at 1.4 to 1.8 GHz while the E cores stayed at 4.3 GHz (2026-12-11, power profile "balanced"); `PIN_E_FIRST` is for measuring what that is worth and is off |
| `src/main.s` | `-t` defaults to 12 | The P and the E cores. As threads of the pool the two low-power cores made every product slower (found for `a1de6d9`, 2026-12-11): a fixed share or a last chunk on a core of 2.5 GHz is what the others wait for. Until 2026-12-24 the default was the server's 24, and threads 14 to 23 all ran on processor 0 |
| `src/model.s`, `model_localize` | Tensors with more than one matrix (the expert stacks) are not copied | Their copy is 20.4 GiB of the 23 GiB of all weights and does not fit in 32 GB beside a desktop. They are read from the mapped file; the private copy is the 2.3 GiB every pass reads |
| `src/qdotf.s`, `src/blas.s` | Kernels for Q4_K, Q5_K and Q6_K rows in the form of the file, picked by `mv_begin` for tensors of those types, with the activation of `act_q8k` | Since [D70](decisions.md#d70) the K kernels of `qdot.s` read only the forms `model_localize` writes when it copies. Rows that are not copied keep the file's form, for which `main` has only the float fallback. These are the K kernels of `fa0f1f3`, with the loops for several activations in 256-bit integers (AVX2), as on this branch before |
| `src/gen.s` | 8 checkpoints (`N_CK`), 2 kept sequences (`N_PARK`), the ends of 4 prompts (`CK_KEEPEND`); `main` has 16, 4 and 6 | Memory: a checkpoint is 63 MB, a kept conversation of 48,000 tokens about 2.2 GB |
| `src/main.s` | `test-linear` and `test-linear-at` take `-b N` | So that the kernels for several activations can be checked without the model (T-KFILE) |
| `gpu/q4g.c`, `gpu/q4g.cl` | A C host with OpenCL kernels that runs all 40 blocks of a prompt batch on the integrated GPU. Not assembly, not part of the engine; `gcc -O2 -o build/q4g gpu/q4g.c -l:libOpenCL.so.1 -lm` | Measured 2026-12-13: 512 tokens in 1.40 s (365 tokens/s), the perplexity of the CPU engine within one standard error. One token a pass is about 5 tokens/s, so generation stays on the CPU. Unchanged since `bd6beaa` |
| `gpu/first-design/` | `zgpu.s` and `q4gpu.c`: the GPU as one more worker of single products. Not built | 30% slower end to end; kept as the record of what did not work. It reads the Q8R rows of `fa0f1f3`, which [D68](decisions.md#d68) rearranged, so on this base it could not be switched on any more and its hooks were taken out of the engine |

## What the branch had before and has not now

- **The `vpdpbusd` kernel for Q8_0 rows.** `a1de6d9` stored those rows as `w + 128` and
  multiplied 32 weights with one instruction. It was written for rows whose values lie in
  order. On `main` the values of four blocks are interleaved, and five kernels read that
  form ([D68](decisions.md#d68), [D71](decisions.md#d71) to [D75](decisions.md#d75),
  [D86](decisions.md#d86)). This branch now has those kernels, in 128-bit integers as on
  the server. What `avx2` and `avx_vnni` are worth on them here is open: the absolute
  value of the weight and the activation with the weight's sign, which those kernels form
  already, are the operands `vpdpbusd` takes, so the stored form would not have to change.
- **Batches of 256 tokens.** `a1de6d9` had `TMAX` 256; this branch has the 128 of `main`.
  The batch code written since (T-BATCH runs it at 128) was never run above that.
- **More copy drafts a round.** `CP_MAX` is a name for the 15 of `main`; nothing changed.

## What it holds while it runs

Not measured on this base. From the parts: 2.3 GiB of copied weights; the state sets,
workspaces and caches of `main`; up to 8 checkpoints of 63 MB; up to 2 kept sequences.
The expert stacks and the two lookup tables are pages of the mapped file, which the
system keeps or drops as memory allows. `-P` copies the tables too (10.5 GB) and is what
this machine has least room for; T-BATCH runs one step with it.

## What has to be run on the laptop

1. `local.mk` with `W` and `MODEL` (and `MTP`), as `local.mk.example` shows, then
   `make check`. T-FWD*, T-BATCH and T-SPEC are what tie the expert stacks read through
   `qdotf.s` to llama.cpp and to single passes.
2. A prompt through `gpu/q4g -k` and then `q4asm serve -k` on its file: the header of
   the file and the size of a state are those of `fa0f1f3`, but whether the engine
   still takes the file (its id of the model files, the caches of the draft block) was
   not tried.
3. The speed against the branch as it was (`bd6beaa`), alternating, on a quiet machine:
   prompt batches and generation. The old branch had the `vpdpbusd` kernel and batches of
   256; this one has the kernels and the draft work of ten more days of `main`.
