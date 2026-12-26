# The Ryzen 9 7950X

The record of the machine the AVX-512 kernels were written and measured on (2026-12-26,
[D92](../decisions.md#d92), [D93](../decisions.md#d93)). It owns the numbers it quotes.

## The machine

| | |
|---|---|
| Processor | AMD Ryzen 9 7950X (Zen 4): 16 cores, 32 hardware threads, 64 MB L3 in two halves |
| Vector instructions | AVX2, FMA, F16C, AVX-512 (F, DQ, BW, VL, VNNI and others). No AVX-VNNI: `vpdpbusd` exists in the EVEX form only, so before D92 the program took the AVX2 kernels here |
| Memory | 62,368 MiB, one memory node |
| Use | A shared server: containers and other sessions run beside the engine. The load average was 7 to 11 during the measurements |

## What the program takes

`./q4asm env`: `processor: AVX2 and AVX-512 with VNNI`, `kernels: avx512 (zk_zen4.s,
kfile.inc)`, 16 threads, `cpus: 0 .. 7 16 .. 23 | 8 .. 15 24 .. 31`: a half on each chiplet. The expert stacks stay in the mapped file.

## Measured

Model: Unsloth's `Qwen4-35B-A3B-UD-Q4_K_XL`. Millions of time-stamp cycles, whole run;
the prompt is 512 random token ids, `-b 64 fwd`; three rounds, the middle one.

| | `Q4ASM_ISA=avx2` | `avx512` | |
|---|---|---|---|
| Prompt, 8 threads | 25,227 | 16,660 | 1.51 times as fast |
| Prompt, 16 threads | 14,635 | 10,228 | 1.43 times |
| of it the Q8_0 rows, 8 threads | 10,651 | 5,198 | 2.05 times |
| `-s 0 gen 60`, 8 threads (one round) | 18,794 | 18,691 | the same: the memory is the limit |

The first form of the Q8_0 kernel, on rows in the order of the file, needed 8,673 for the
rows and 20,135 for the prompt with 8 threads; storing eight blocks in turn gave the rest.

Generation (D93), `-t 8 -s gain -F data/draft-ids.txt serve`, temperature 0, nine requests of
at most 140 tokens, the server's own figures in tokens a second; the answers are the same in all rows:

| | Turkish | code | English | JSON | all |
|---|---|---|---|---|---|
| Eight cores of one chiplet (before) | 28.4 | 38.2 | 34.1 | 44.2 | 32.7 |
| Four of each | 32.6 | 43.6 | 39.0 | 51.5 | 37.6 |
| and the thresholds of this machine | 33.8 | 48.3 | 42.2 | 53.9 | 39.7 |
| Nine other requests, before | 34.1 | 38.9 | 28.7 | 37.7 | 35.0 |
| the same, after | 39.1 | 48.1 | 34.1 | 46.8 | 41.5 |

With the engine of the development server merged in ([D94](../decisions.md#d94)), the two sets again,
four cores of each chiplet: 38.6 before and 40.1 after, 42.1 before and 42.7 after.

The memory gives 69 to 71 GB/s to 8, 12 or 16 threads (`tools/membw.c`), with and without
2 MB pages. A prompt of 512 tokens with `-b 128`: 16,296 with 8 threads, 11,691 with 12,
9,577 with 16.

## Checks

On this machine, 2026-12-26, on the build of D94: T-PLACE, T-ARGS,
T-GGUF, T-LIST, T-DEQUANT, T-EXP, T-MATH, T-LINEAR, T-LORA, T-KFILE, T-TOKFILE, T-IO,
T-ABS, T-MAKE, T-MACENV, T-HC, T-ISA with the model (the logits of 48 tokens the same with avx,
avx2 and avx512), T-CHAT, T-BATCH, T-TWO, T-SPEC, T-SRV and T-AGAIN pass; with the macOS
stand-in T-ARGS and T-KFILE. Not run: the checks against llama.cpp (T-TOK, T-FWD), which is
not installed here, T-MACHO (`llvm-objdump` is missing), and T-MACEMU as a whole.
